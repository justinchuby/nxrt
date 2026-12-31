//! Single-dispatch standard math on BHWC float vectors and packed half ports.
use super::*;
pub(super) mod split;
use nxrt_ir::standard_math::{Math, gated, unary};

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Standard(Math),
    Softplus,
    Exp,
}

impl Operation {
    fn input_count(self) -> usize {
        match self {
            Self::Standard(math) => math.input_count(),
            Self::Softplus | Self::Exp => 1,
        }
    }

    fn axis(self, rank: usize) -> std::result::Result<Option<usize>, String> {
        match self {
            Self::Standard(math) => math.axis(rank),
            Self::Softplus | Self::Exp => Ok(None),
        }
    }
}

// Packed GLU kernels widen both operands in registers, evaluate in FP32 and
// round only the product. Drop explicit casts only for that exact boundary.
pub(super) fn fuse_gated_casts(g: &mut Graph) {
    if !g
        .nodes()
        .values()
        .any(|n| matches!(n.op_type.as_str(), "SwiGLU" | "GeGLU"))
    {
        return;
    }
    let captures = g
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect::<std::collections::HashSet<_>>();
    let private = |v| !g.outputs().contains(&v) && !captures.contains(&v) && g.uses(v).len() == 1;
    let groups: Vec<_> = g
        .nodes()
        .values()
        .filter_map(|gate| {
            if !matches!(gate.op_type.as_str(), "SwiGLU" | "GeGLU") {
                return None;
            }
            let (_, DataType::Float32) = checked_math(g, gate, g.effective_opset(gate)?)? else {
                return None;
            };
            let [Some(product)] = gate.outputs() else {
                return None;
            };
            if !private(*product) {
                return None;
            }
            let narrow = g.node(g.uses(*product)[0].0);
            let cast = |n: &Node| {
                if n.has_runtime_artifact() || !n.overload.is_empty() {
                    return None;
                }
                crate::cast::cast_target(n, g.effective_opset(n)?)
            };
            let dtype = cast(narrow)?;
            let [Some(output)] = narrow.outputs() else {
                return None;
            };
            let shape = logical_shape(g, *product).ok()?;
            if !matches!(dtype, DataType::Float16 | DataType::BFloat16)
                || g.value(*output).dtype() != dtype
                || logical_shape(g, *output).ok()? != shape
            {
                return None;
            }
            let mut ids = vec![gate.id(), narrow.id()];
            let mut inputs = Vec::new();
            for v in gate.input_values() {
                let widen = g.node(g.value(v).producer()?);
                if !private(v) || cast(widen)? != DataType::Float32 {
                    return None;
                }
                let raw = widen.input_values().next()?;
                if g.value(raw).dtype() != dtype || logical_shape(g, raw).ok()? != shape {
                    return None;
                }
                ids.push(widen.id());
                inputs.push(Some(raw));
            }
            let fused = gate
                .clone()
                .with_inputs(inputs)
                .with_outputs(vec![Some(*output)]);
            Some((ids, fused))
        })
        .collect();
    if !groups.is_empty() {
        g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
    }
}

pub(super) fn parse(g: &Graph, node: &Node, version: u64) -> Option<Operation> {
    let (math, dtype) = checked_math(g, node, version)?;
    // The vector FP32 GLU shaders and projection fusions are handled separately.
    (dtype != DataType::Float32 || math.input_count() == 1).then_some(math)
}

pub(super) fn standalone(g: &Graph, node: &Node) -> bool {
    checked_math(g, node, g.effective_opset(node).unwrap_or(0))
        .is_some_and(|(math, dtype)| dtype != DataType::Float32 || math.input_count() == 2)
}

fn checked_math(g: &Graph, node: &Node, version: u64) -> Option<(Operation, DataType)> {
    let x = g.value(node.input_values().next()?);
    let math = if matches!(node.op_type.as_str(), "Softplus" | "Exp")
        && version >= 6
        && node.is_default_domain()
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && node.attributes.is_empty()
        && matches!(node.inputs(), [Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && matches!(x.dtype(), DataType::Float16 | DataType::BFloat16)
    {
        if node.op_type == "Exp" {
            Operation::Exp
        } else {
            Operation::Softplus
        }
    } else {
        Operation::Standard(unary(node, version).or_else(|| gated(node, version))?)
    };
    if !matches!(
        x.dtype(),
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return None;
    }
    let shape = x.tensor_shape()?;
    if shape.contains(&nxrt_ir::Dim::Static(0))
        || (x.dtype() == DataType::Float32 && math.input_count() == 2 && shape.len() > 4)
    {
        return None;
    }
    math.axis(shape.len()).ok()?;
    if node.input_values().chain(node.output_values()).any(|id| {
        let v = g.value(id);
        // Independently inferred projections may name the same dynamic
        // sequence differently. Concrete specialization checks every extent.
        v.dtype() != x.dtype()
            || v.tensor_shape().is_none_or(|dims| {
                !dims
                    .iter()
                    .map(|d| d.as_static())
                    .eq(shape.iter().map(|d| d.as_static()))
            })
    }) {
        return None;
    }
    if matches!(math, Operation::Standard(Math::SwiGlu { alpha }) if !alpha.is_finite()) {
        return None;
    }
    Some((math, x.dtype()))
}

// Return (vector steps, vector stride, shared prefix across lanes).
// A trailing singleton can have inner == 1 without being a channel scan.
fn vector_scan(length: usize, inner: usize, channels: usize) -> (usize, usize, bool) {
    let slices = channels.div_ceil(4);
    if length == 1 {
        (1, 1, false)
    } else if inner == 1 && channels > 1 {
        (slices, 1, true)
    } else {
        (length, inner / channels * slices, false)
    }
}

pub(super) fn emit(
    g: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    op: Operation,
) -> Result<Value> {
    let shape = logical_shape(g, output)?;
    let total = nxrt_ir::checked_numel(&shape)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| {
            unsupported(
                node,
                "expected nonempty math tensor within signed index limits",
            )
        })?;
    let target = tensor(g, output)?;
    if inputs.len() != op.input_count() || inputs.iter().any(|v| v.shape() != target.shape()) {
        return Err(unsupported(
            node,
            "expected matching input and output layouts",
        ));
    }
    let axis = op.axis(shape.len()).map_err(|e| unsupported(node, e))?;
    let length = axis.map_or(1, |a| shape[a]);
    let inner = axis.map_or(1, |a| shape[a + 1..].iter().product());
    let dtype = g.value(output).dtype();
    let mut ports = vec![(c"src", &inputs[0])];
    if let [_, up] = inputs {
        ports.push((c"up", up));
    }

    // For a channel scan, one thread carries its prefix across all four lanes
    // and the following slices. Other axes have four independent prefixes.
    let scan = axis.is_some();
    let (bindings, read, write, steps, stride, workers, lanes, shared) = if dtype
        == DataType::Float32
    {
        let [_, h, w, c] = target.shape().map(|x| x as usize);
        let slices = c.div_ceil(4);
        let rows = total / c;
        let (steps, stride, channel) = vector_scan(length, inner, c);
        let read = format!(
            r#"
    uint slice = idx % {slices}u;
    uint row = idx / {slices}u;
    uint x = row % {w}u;
    uint y = row / {w}u % {h}u;
    uint b = row / {w}u / {h}u;
    float4 values = args.src.Read(x, y, slice, b);
    float4 results = float4(0.0f);
"#
        );
        (
            String::new(),
            read,
            "args.output.Write(results, x, y, slice, b);".to_owned(),
            steps,
            stride,
            rows * slices / steps,
            4,
            channel,
        )
    } else {
        let elem = if dtype == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };
        let mut bindings = format!(
            r#"
  device const {elem}* data = reinterpret_cast<device const {elem}*>(args.src.GetHandle());
  device {elem}* dest = reinterpret_cast<device {elem}*>(args.output.GetHandle());"#
        );
        if inputs.len() == 2 {
            bindings.push_str(&format!("\n  device const {elem}* up = reinterpret_cast<device const {elem}*>(args.up.GetHandle());"));
        }
        if total % 2 == 1 {
            bindings.push_str(&format!("\n  if (tid == 0) dest[{total}] = {elem}(0);"));
        }
        (
            bindings,
            "float4 values = float4(float(data[idx])); float4 results;".to_owned(),
            format!("dest[idx] = {elem}(results.x);"),
            length,
            inner,
            total / length,
            1,
            false,
        )
    };
    // Metal fast math can fold floating-point infinity/NaN comparisons.
    // Use bit tests for the empty prefix and non-finite inputs.
    let state = if scan {
        "float4 peak = float4(as_type<float>(0xff800000u)); float4 rest = float4(0.0f);"
    } else {
        ""
    };
    let carry = if shared { "0" } else { "lane" };
    let channels = target.shape()[3];
    let mask = if dtype == DataType::Float32 && channels % 4 != 0 {
        format!("if (4u * slice + lane >= {channels}u) break;")
    } else {
        String::new()
    };
    let body = match op {
        Operation::Standard(math) => expression(math, carry, "float(up[idx])"),
        Operation::Exp => "float result = exp(v);".into(),
        Operation::Softplus => format!(
            "float value = v; {} float result = value;",
            crate::unary_shader::SOFTPLUS
        ),
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  uint tid = ucl::GetGlobalId<0>();
  if (tid >= {workers}u) return;
  {bindings}
  {state}
  uint base = (tid / {stride}u) * {steps}u * {stride}u + tid % {stride}u;
  for (uint step = 0; step < {steps}u; ++step) {{
    uint idx = base + step * {stride}u;
    {read}
    for (uint lane = 0; lane < {lanes}u; ++lane) {{
      {mask}
      float v = values[lane];
      {body}
      results[lane] = result;
    }}
    {write}
  }}
}}
"#
    );
    // SAFETY: shape equality and checked element counts bound every pass.
    // Each thread owns an entire scan line or one disjoint vector. Odd half
    // ports have one final padding lane in the last transport word.
    let result = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", target)],
            Some([workers as u32, 1, 1]),
            None,
        )
    }?;
    Ok(result[0].clone())
}

fn expression(op: Math, carry: &str, up: &str) -> String {
    use crate::stable_unary::Operation;
    match op {
        Math::Expm1 => format!("float x = v; {}", Operation::Expm1.scalar()),
        Math::Log1p => format!("float x = v; {}", Operation::Log1p.scalar()),
        Math::LogCumSumExp { .. } => format!(
            r#"
      float m = peak[{carry}], r = rest[{carry}];
      uint mv = as_type<uint>(m), xv = as_type<uint>(v);
      uint ma = mv & 0x7fffffffu, xa = xv & 0x7fffffffu;
      if (ma <= 0x7f800000u) {{
        if (xa > 0x7f800000u || xv == 0x7f800000u || mv == 0xff800000u) m = v;
        else if (xa < 0x7f800000u && ma < 0x7f800000u) {{
          if (v > m) {{ r = (1.0f + r) * exp(m - v); m = v; }}
          else r += exp(v - m);
        }}
      }}
      peak[{carry}] = m;
      rest[{carry}] = r;
      float x = r;
      {log1p}
      result = (as_type<uint>(m) & 0x7fffffffu) < 0x7f800000u ? m + result : m;
"#,
            log1p = Operation::Log1p.scalar()
        ),
        Math::SwiGlu { alpha } => format!(
            r#"
      float s = v * as_type<float>({}u);
      float e = exp(-fabs(s));
      float result = v * ((s >= 0.0f ? 1.0f : e) / (1.0f + e)) * {up};
"#,
            alpha.to_bits()
        ),
        Math::GeGlu { tanh } => {
            let gate = if tanh {
                "float gate = tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f));"
            } else {
                r#"float z = fabs(v) * 0.7071067812f;
      float t = 1.0f / (1.0f + 0.3275911f * z);
      float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
      float gate = copysign(1.0f - p * exp(-z*z), v);"#
            };
            format!(
                "{gate}\n      float result = (as_type<uint>(v) == 0xff800000u ? 0.0f : 0.5f * v * (1.0f + gate)) * {up};"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    fn graph(name: &str, dtype: DataType, axis: Option<i64>) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, up, y] =
            std::array::from_fn(|_| graph.create_value(dtype, static_shape([3, 3, 5])));
        let ids = if matches!(name, "SwiGLU" | "GeGLU") {
            vec![x, up]
        } else {
            vec![x]
        };
        let mut node = Node::new(
            NodeId(0),
            name,
            ids.iter().copied().map(Some).collect(),
            vec![y],
        );
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        graph.set_inputs(ids);
        graph.set_outputs(vec![y]);
        graph.insert_node(node);
        graph
    }

    // Nine odd-width rows force both half-word alignments and output padding.
    fn split_gate(g: &Graph, starts: [i64; 2], bias: bool) -> Graph {
        let mut g = g.clone();
        let dtype = g.value(g.inputs()[0]).dtype();
        let mut packed = logical_shape(&g, g.inputs()[0]).unwrap();
        let width = *packed.last().unwrap();
        *packed.last_mut().unwrap() = width * 2;
        let x = g.create_value(dtype, static_shape(packed.clone()));
        let parts = g.inputs().to_vec();
        let src = if bias {
            let b = g.create_value(dtype, static_shape([width * 2]));
            let sum = g.create_value(dtype, static_shape(packed));
            g.set_inputs(vec![x, b]);
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(b)],
                vec![sum],
            ));
            sum
        } else {
            g.set_inputs(vec![x]);
            x
        };
        for (y, start) in parts.into_iter().zip(starts) {
            let mut args = vec![Some(src)];
            for value in [start, start + width as i64, -1] {
                let id = g.create_value(DataType::Int64, static_shape([1]));
                g.set_initializer(
                    id,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(
                            DataType::Int64,
                            vec![1],
                            value.to_le_bytes().to_vec(),
                        )
                        .into(),
                    ),
                );
                args.push(Some(id));
            }
            g.insert_node(Node::new(NodeId(0), "Slice", args, vec![y]));
        }
        g
    }

    pub(super) fn projected_gate(
        name: &str,
        dt: DataType,
        [rows, k, width]: [usize; 3],
        biased: bool,
        reverse: bool,
    ) -> (Graph, Graph, Graph) {
        let mut base = graph(name, dt, None);
        for id in base
            .inputs()
            .iter()
            .chain(base.outputs())
            .copied()
            .collect::<Vec<_>>()
        {
            base.value_mut(id).set_shape(static_shape([1, rows, width]));
        }
        let offset = width as i64;
        let gate = split_gate(
            &base,
            if reverse { [offset, 0] } else { [0, offset] },
            biased,
        );
        let mut combined = gate.clone();
        let y = combined.inputs()[0];
        let x = combined.create_value(dt, static_shape([1, rows, k]));
        let w = combined.create_value(dt, static_shape([2 * width, k]));
        let mut product = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(w)], vec![y]);
        product
            .attributes
            .insert("transB".into(), Attribute::Int(1));
        let mut ports = vec![x, w];
        ports.extend_from_slice(&combined.inputs()[1..]);
        combined.set_inputs(ports);
        combined.insert_node(product);
        let mut projection = combined.clone();
        projection.set_outputs(vec![y]);
        projection.set_inputs(vec![x, w]);
        projection.remove_nodes(&gate.nodes().keys().collect::<Vec<_>>());
        (combined, projection, gate)
    }

    fn bias_first(g: &mut Graph, shape: &[usize]) {
        let add = g.nodes().values().find(|n| n.op_type == "Add").unwrap();
        let id = add.id();
        let bias = add.inputs()[1].unwrap();
        let x = g.replace_input(id, 0, Some(bias));
        g.replace_input(id, 1, x);
        g.value_mut(bias)
            .set_shape(static_shape(shape.iter().copied()));
    }

    #[test]
    fn projected_gate_folds_commuted_channel_bias_only() {
        for name in ["SwiGLU", "GeGLU"] {
            for (shape, fused) in [
                (&[128][..], true),
                (&[1, 128], true),
                (&[1, 1, 128], true),
                (&[1, 128, 1], false),
                (&[1, 128, 128], false),
            ] {
                let (mut g, _, _) =
                    projected_gate(name, DataType::Float16, [128, 128, 64], true, false);
                bias_first(&mut g, shape);
                g.validate().unwrap();
                let mut skipped = Default::default();
                assert_eq!(split::find(&g, &mut skipped, 16384).len(), 1);
                assert_eq!(skipped.len(), if fused { 4 } else { 2 }, "{name} {shape:?}");
            }
        }
    }

    #[test]
    fn projected_gate_requires_private_products_and_packed_strides() {
        for (name, biased) in [("GeGLU", true), ("SwiGLU", false)] {
            let skipped = |g: &Graph, scratch| {
                let mut skip = std::collections::HashSet::new();
                assert_eq!(split::find(g, &mut skip, scratch).len(), 1);
                skip.len()
            };
            let base = 2 + usize::from(biased);
            let (mut g, projection, _) =
                projected_gate(name, DataType::Float16, [128, 128, 64], biased, true);
            g.validate().unwrap();
            assert_eq!(skipped(&g, 16384), base + 1);
            assert_eq!(skipped(&g, 4096), base + 1);
            assert_eq!(skipped(&g, 4095), base);
            let (small, _, _) = projected_gate(name, DataType::Float16, [32, 72, 96], biased, true);
            assert_eq!(skipped(&small, 4096), base + 1);
            assert_eq!(skipped(&small, 4095), base);
            let (edge, _, _) =
                projected_gate(name, DataType::Float16, [100, 128, 128], biased, true);
            assert_eq!(skipped(&edge, 16383), base);
            assert_eq!(skipped(&edge, 16384), base + 1);
            g.add_output(projection.outputs()[0]);
            assert_eq!(skipped(&g, 16384), base);
            for (dims, fused) in [
                ([129, 128, 64], true),
                ([100, 128, 128], true),
                ([129, 136, 68], true),
                ([17, 72, 28], false),
                ([49, 128, 128], false),
                ([81, 128, 128], false),
                ([3, 128, 64], false),
                ([128, 127, 64], false),
                ([128, 128, 66], false),
            ] {
                let (tail, _, _) = projected_gate(name, DataType::Float16, dims, biased, false);
                assert_eq!(
                    skipped(&tail, 16384),
                    base + usize::from(fused),
                    "{name} {dims:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_projected_gate_preserves_both_rounding_points() -> anyhow::Result<()> {
        for dt in [DataType::Float16, DataType::BFloat16] {
            let data = |n, seed| {
                (0..n)
                    .map(|i| {
                        let v = ((i * seed % 1009) as f32 - 504.) / 1327.;
                        if dt == DataType::Float16 {
                            half::f16::from_f32(v).to_bits()
                        } else {
                            half::bf16::from_f32(v).to_bits()
                        }
                    })
                    .collect::<Vec<_>>()
            };
            for (name, biased, reverse, dims) in [
                ("GeGLU", true, true, [128, 128, 64]),
                ("GeGLU", true, true, [192, 256, 320]),
                ("GeGLU", true, true, [137, 152, 132]),
                ("SwiGLU", false, false, [128, 128, 64]),
                ("GeGLU", false, false, [64, 136, 128]),
                ("SwiGLU", true, true, [64, 136, 128]),
                ("GeGLU", true, false, [192, 136, 192]),
                ("SwiGLU", true, false, [128, 128, 192]),
                ("GeGLU", true, false, [32, 72, 96]),
                ("GeGLU", true, true, [100, 128, 128]),
                ("SwiGLU", true, false, [129, 136, 68]),
                ("GeGLU", false, false, [161, 136, 156]),
                ("SwiGLU", false, true, [128, 128, 124]),
            ] {
                let [rows, k, width] = dims;
                let x = data(rows * k, 43);
                let w = data(2 * width * k, 71);
                let b = data(2 * width, 37);
                let (mut g, projection, gate) = projected_gate(name, dt, dims, biased, reverse);
                if biased && !reverse {
                    bias_first(&mut g, &[1, 1, 2 * width]);
                }
                let projected = run_typed_metal(&projection, &[&x, &w], dt, 0)?;
                let mut args = vec![x.as_slice(), w.as_slice()];
                let mut stages = vec![projected.as_slice()];
                if biased {
                    args.push(&b);
                    stages.push(&b);
                }
                let expected = run_typed_metal(&gate, &stages, dt, 0)?;
                #[cfg(all(target_os = "macos", feature = "fusion-ablation"))]
                if dims == [128, 128, 64] {
                    use crate::drift::tests::decoder_block::host_run;
                    for (source, op, data) in [
                        (g.clone(), "ProjectedGLU", &args),
                        (gate.clone(), "SplitGLU", &stages),
                    ] {
                        crate::drift::graph::check_replay(
                            source,
                            crate::fusion::Rules::DriftSplitGate,
                            op,
                            |exe| {
                                let pack = |v: &[u16]| {
                                    v.chunks_exact(2)
                                        .map(|w| {
                                            f32::from_bits(
                                                u32::from(w[0]) | (u32::from(w[1]) << 16),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                };
                                let mut buffers = data.iter().map(|v| pack(v)).collect::<Vec<_>>();
                                let n = buffers.len();
                                buffers.push(vec![f32::NAN; expected.len() / 2]);
                                host_run(exe, &mut buffers, &[0, 1, 2][..n], &[n])?;
                                assert!(
                                    buffers[n]
                                        .iter()
                                        .zip(pack(&expected))
                                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                                    "{op} {name} {dt:?}"
                                );
                                Ok(())
                            },
                        )?;
                    }
                }
                let actual = run_typed_metal(&g, &args, dt, 0)?;
                assert_eq!(
                    actual.iter().zip(&expected).position(|(a, b)| a != b),
                    None,
                    "{name} {dt:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn split_gate_preserves_visible_and_overlapping_slices() {
        for name in ["SwiGLU", "GeGLU"] {
            for dtype in [DataType::Float16, DataType::BFloat16] {
                let base = graph(name, dtype, None);
                for (starts, bias) in [([0, 5], false), ([5, 0], true)] {
                    let mut g = split_gate(&base, starts, bias);
                    let mut skip = Default::default();
                    assert_eq!(split::find(&g, &mut skip, 0).len(), 1);
                    assert_eq!(skip.len(), 2 + usize::from(bias));
                    #[cfg(target_os = "macos")]
                    crate::drift::tests::assert_single_shader(&g).unwrap();
                    let sliced = g.node(NodeId(0)).input_values().next().unwrap();
                    let src = g
                        .node(g.value(sliced).producer().unwrap())
                        .input_values()
                        .next()
                        .unwrap();
                    if bias {
                        bias_first(&mut g, &[1, 1, 10]);
                        #[cfg(target_os = "macos")]
                        crate::drift::tests::assert_single_shader(&g).unwrap();
                        g.set_outputs(vec![base.outputs()[0], src]);
                        skip.clear();
                        assert_eq!(split::find(&g, &mut skip, 0).len(), 1);
                        assert_eq!(skip.len(), 2);
                    }
                    g.set_outputs(vec![base.outputs()[0], sliced]);
                    assert!(split::find(&g, &mut Default::default(), 0).is_empty());
                }
                let overlap = split_gate(&base, [0, 4], true);
                assert!(split::find(&overlap, &mut Default::default(), 0).is_empty());
            }
        }
    }

    fn wrapped_gate(name: &str, dt: DataType) -> Graph {
        let mut g = graph(name, DataType::Float32, None);
        let mut ports = Vec::new();
        let cast = |input, output, dtype: DataType| {
            let mut n = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
            n.attributes
                .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
            n
        };
        for v in g.inputs().to_vec() {
            let raw = g.create_value(dt, static_shape([3, 3, 5]));
            ports.push(raw);
            g.insert_node(cast(raw, v, DataType::Float32));
        }
        g.set_inputs(ports);
        let out = g.create_value(dt, static_shape([3, 3, 5]));
        g.insert_node(cast(g.outputs()[0], out, dt));
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn gated_casts_require_private_matching_precision() {
        for name in ["SwiGLU", "GeGLU"] {
            for dt in [DataType::Float16, DataType::BFloat16] {
                let original = wrapped_gate(name, dt);
                let mut fused = original.clone();
                fuse_gated_casts(&mut fused);
                assert_eq!(fused.nodes().len(), 1);
                let op = fused.nodes().values().next().unwrap();
                assert_eq!(op.op_type, name);
                assert!(op.input_values().eq(fused.inputs().iter().copied()));
                assert!(op.output_values().eq(fused.outputs().iter().copied()));
                #[cfg(target_os = "macos")]
                crate::drift::tests::assert_single_shader(&original).unwrap();
                for value in original
                    .node(NodeId(0))
                    .input_values()
                    .chain(original.node(NodeId(0)).output_values())
                {
                    let mut exposed = original.clone();
                    exposed.set_outputs(vec![original.outputs()[0], value]);
                    fuse_gated_casts(&mut exposed);
                    assert_eq!(exposed.nodes().len(), 4);
                }
                let mut mixed = original.clone();
                let input = mixed.create_value(DataType::Float32, static_shape([3, 3, 5]));
                let first = mixed.node(NodeId(0)).inputs()[0].unwrap();
                mixed.replace_input(mixed.value(first).producer().unwrap(), 0, Some(input));
                fuse_gated_casts(&mut mixed);
                assert_eq!(mixed.nodes().len(), 4);
            }
        }
    }

    #[test]
    fn scan_covers_each_logical_prefix_in_order() {
        for shape in [
            &[3, 5, 1][..],
            &[2, 3, 5],
            &[2, 3, 5, 2, 7, 1],
            &[1, 1, 1, 1],
        ] {
            let c = wire_shape(shape).unwrap()[3] as usize;
            let slices = c.div_ceil(4);
            let total = shape.iter().product::<usize>();
            for (axis, &len) in shape.iter().enumerate() {
                let inner = shape[axis + 1..].iter().product();
                let (steps, stride, shared) = vector_scan(len, inner, c);
                let mut seen = vec![false; total];
                for tid in 0..total / c * slices / steps {
                    let mut prev = [None; 4];
                    for step in 0..steps {
                        let idx = (tid / stride * steps + step) * stride + tid % stride;
                        for lane in 0..4 {
                            let ch = idx % slices * 4 + lane;
                            if ch >= c {
                                continue;
                            }
                            let i = idx / slices * c + ch;
                            assert!(!std::mem::replace(&mut seen[i], true));
                            let last = &mut prev[if shared { 0 } else { lane }];
                            assert_eq!(
                                *last,
                                (!(i / inner).is_multiple_of(len)).then(|| i - inner)
                            );
                            *last = Some(i);
                        }
                    }
                }
                assert!(seen.into_iter().all(|v| v));
            }
        }
    }

    #[test]
    fn validates_math29_before_claim() {
        for (op, _) in nxrt_ir::standard_math::OPS {
            for dt in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
                let mut g = graph(op, dt, None);
                assert!(
                    admits_source(&g) && admits_default_whole_partition(&g, true),
                    "{op} {dt:?}"
                );
                assert_eq!(
                    standalone_graph_op(&g, g.node(NodeId(0))),
                    dt != DataType::Float32 || matches!(op, "SwiGLU" | "GeGLU")
                );
                g.set_opset_import("", 27);
                assert!(!standalone_graph_op(&g, g.node(NodeId(0))));
                assert!(!admits_source(&g));
            }
            assert!(!admits_source(&graph(op, DataType::Float64, None)));
        }
        for (op, axis) in [
            ("LogCumSumExp", -4),
            ("LogCumSumExp", 3),
            ("Expm1", 0),
            ("Log1p", 1),
        ] {
            assert!(!admits_source(&graph(op, DataType::Float32, Some(axis))));
        }
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_math29() -> anyhow::Result<()> {
        let input: Vec<_> = (0..45)
            .map(|i| [1e-7_f32, -1e-7, -0.5, 0.25, 2.0][i % 5])
            .collect();
        for name in ["Expm1", "Log1p"] {
            let out = run_static_metal(&graph(name, DataType::Float32, None), &[&input])?;
            for (&x, &v) in input.iter().zip(&out) {
                let expected = if name == "Log1p" {
                    x.ln_1p()
                } else {
                    x.exp_m1()
                };
                assert!(
                    (v - expected).abs() < expected.abs() * 2e-5,
                    "{name}({x}): {v} vs {expected}"
                );
            }
        }
        let limits = [-1.0, -2.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN].repeat(9);
        let logs = run_static_metal(&graph("Log1p", DataType::Float32, None), &[&limits])?;
        let exps = run_static_metal(&graph("Expm1", DataType::Float32, None), &[&limits])?;
        assert_eq!(logs[0], f32::NEG_INFINITY);
        assert!(logs[1].is_nan() && logs[2].is_nan() && logs[4].is_nan());
        assert_eq!(logs[3], f32::INFINITY);
        assert_eq!(&exps[2..4], &[-1., f32::INFINITY]);
        assert!(exps[4].is_nan());
        let data: Vec<_> = (0..45)
            .map(|i| ((i * 17 % 23) as f32 - 11.) * 100.)
            .collect();
        for (axis, stride, steps) in [(None, 15, 3), (Some(1), 5, 3), (Some(-1), 1, 5)] {
            let out = run_static_metal(&graph("LogCumSumExp", DataType::Float32, axis), &[&data])?;
            for (i, &v) in out.iter().enumerate() {
                let start = i - (i / stride % steps) * stride;
                let line = (start..=i).step_by(stride).map(|j| data[j]);
                let m = line.clone().fold(f32::NEG_INFINITY, f32::max);
                let expected = m + line.map(|x| (x - m).exp()).sum::<f32>().ln();
                assert!(
                    (v - expected).abs() < 1e-4,
                    "{axis:?} at {i}: {v} vs {expected}"
                );
            }
        }
        let data = [
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            1.,
            f32::INFINITY,
            f32::NAN,
        ]
        .repeat(9);
        let out = run_static_metal(
            &graph("LogCumSumExp", DataType::Float32, Some(-1)),
            &[&data],
        )?;
        for row in out.chunks_exact(5) {
            assert_eq!(row[..4], data[..4]);
            assert!(row[4].is_nan());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_math29_half() -> anyhow::Result<()> {
        for dt in [DataType::Float16, DataType::BFloat16] {
            let fp16 = dt == DataType::Float16;
            let bits = |v| {
                if fp16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let decode = |v| {
                if fp16 {
                    half::f16::from_bits(v).to_f32()
                } else {
                    half::bf16::from_bits(v).to_f32()
                }
            };
            let up = [2., -1., 1.5, 0.5, -2.].map(bits).repeat(9);
            for name in [
                "Softplus",
                "Exp",
                "Expm1",
                "Log1p",
                "LogCumSumExp",
                "SwiGLU",
                "GeGLU",
                "tanh",
            ] {
                let mut g = graph(if name == "tanh" { "GeGLU" } else { name }, dt, None);
                let mut data = [-0.5, -0.25, 0., 0.25, 1.].map(bits).repeat(9);
                if name == "tanh" {
                    data[..4].copy_from_slice(&[-100., -14., 14., 100.].map(bits));
                }
                let mut inputs = vec![data.as_slice()];
                if g.inputs().len() == 2 {
                    inputs.push(&up);
                }
                if name == "SwiGLU" {
                    g.node_mut(NodeId(0))
                        .attributes_mut()
                        .insert("alpha".into(), Attribute::Float(1.702));
                }
                if name == "tanh" {
                    g.node_mut(NodeId(0))
                        .attributes_mut()
                        .insert("approximate".into(), Attribute::String(b"tanh".to_vec()));
                }
                let out = run_typed_metal(&g, &inputs, dt, bits(f32::NAN))?;
                if inputs.len() == 2 {
                    let raw: Vec<_> = (0..90).map(|i| bits((i as f32 - 41.) / 17.)).collect();
                    let bias: Vec<_> = (0..10).map(|i| bits((i as f32 - 3.) / 13.)).collect();
                    for (starts, biased) in [([0, 5], false), ([5, 0], true)] {
                        let split = split_gate(&g, starts, biased);
                        let parts = starts.map(|start| {
                            (0..45)
                                .map(|i| {
                                    let c = i % 5 + start as usize;
                                    let x = raw[i / 5 * 10 + c];
                                    if biased {
                                        bits(decode(x) + decode(bias[c]))
                                    } else {
                                        x
                                    }
                                })
                                .collect::<Vec<_>>()
                        });
                        let expected =
                            run_typed_metal(&g, &[&parts[0], &parts[1]], dt, bits(f32::NAN))?;
                        let mut feeds = vec![raw.as_slice()];
                        if biased {
                            feeds.push(&bias);
                        }
                        assert_eq!(
                            run_typed_metal(&split, &feeds, dt, bits(f32::NAN))?,
                            expected,
                            "{name} {dt:?} {biased}"
                        );
                    }
                    let mut wrapped = wrapped_gate(&g.node(NodeId(0)).op_type, dt);
                    *wrapped.node_mut(NodeId(0)).attributes_mut() =
                        g.node(NodeId(0)).attributes.clone();
                    assert_eq!(run_typed_metal(&wrapped, &inputs, dt, bits(f32::NAN))?, out);
                }
                for (i, &v) in out.iter().enumerate() {
                    let x = decode(data[i]);
                    let y = decode(up[i]);
                    let expected = match name {
                        "Softplus" => x.exp().ln_1p(),
                        "Exp" => x.exp(),
                        "Expm1" => x.exp_m1(),
                        "Log1p" => x.ln_1p(),
                        "LogCumSumExp" => x + ((i / 15 + 1) as f32).ln(),
                        "SwiGLU" => x * y / (1. + (-1.702 * x).exp()),
                        "tanh" => {
                            0.5 * x * y * (1. + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh())
                        }
                        _ => [-0.15426877, -0.10032342, 0., 0.14967659, 0.841_344_7][i % 5] * y,
                    };
                    let tol = if fp16 { 0.001 } else { 0.008 };
                    assert!(
                        (decode(v) - expected).abs() <= tol * expected.abs().max(0.1),
                        "{dt:?} {name} at {i}: {} vs {expected}",
                        decode(v)
                    );
                }
                if name == "GeGLU" {
                    let mut chain = Graph::new();
                    chain.set_opset_import("", 29);
                    let [a, gate, u, y] =
                        std::array::from_fn(|_| chain.create_value(dt, static_shape([3, 3, 5])));
                    let w = chain.create_value(dt, static_shape([5, 5]));
                    chain.set_inputs(vec![a, w, u]);
                    chain.set_outputs(vec![y]);
                    let mut gemm = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(w)], vec![gate]);
                    gemm.attributes.insert("transB".into(), Attribute::Int(1));
                    chain.insert_node(gemm);
                    chain.insert_node(Node::new(
                        NodeId(1),
                        "GeGLU",
                        vec![Some(gate), Some(u)],
                        vec![y],
                    ));
                    let eye: Vec<_> = (0..25)
                        .map(|i| bits(if i % 6 == 0 { 1. } else { 0. }))
                        .collect();
                    assert_eq!(
                        run_typed_metal(&chain, &[&data, &eye, &up], dt, bits(f32::NAN))?,
                        out
                    );
                }
            }
        }
        Ok(())
    }
}
