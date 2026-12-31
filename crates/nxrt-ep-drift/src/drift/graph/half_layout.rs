//! Packed floating-point layouts. Preserve each payload bit across permutations.
use super::*;

pub(super) fn permutation(g: &Graph, n: &Node) -> Option<Vec<usize>> {
    let ([Some(x)], [Some(y)]) = (n.inputs(), n.outputs()) else {
        return None;
    };
    let (x, y) = (g.value(*x), g.value(*y));
    let (a, b) = (x.tensor_shape()?, y.tensor_shape()?);
    if !n.is_default_domain()
        || n.op_type != "Transpose"
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || !is_flat_packed_float(x.dtype())
        || x.dtype() != y.dtype()
        || a.len() != b.len()
        || n.attributes.keys().any(|k| k != "perm")
    {
        return None;
    }
    let perm = match n.attr("perm") {
        Some(p) => p
            .as_ints()?
            .iter()
            .map(|&v| usize::try_from(v).ok())
            .collect::<Option<Vec<_>>>()?,
        None => (0..a.len()).rev().collect(),
    };
    let mut seen = vec![false; a.len()];
    if perm.len() != a.len()
        || !perm.iter().zip(b).all(|(&axis, d)| {
            a.get(axis).is_some_and(
                |src| !matches!((src.as_static(), d.as_static()), (Some(m), Some(n)) if m != n),
            ) && !std::mem::replace(&mut seen[axis], true)
        })
    {
        return None;
    }
    Some(perm)
}

pub(super) fn packed_rotary(g: &Graph, n: &Node) -> bool {
    if n.op_type != "RotaryEmbedding"
        || !n.is_default_domain()
        || n.has_runtime_artifact()
        || !n.overload.is_empty()
        || g.effective_opset(n).unwrap_or(0) < 23
        || !cfg!(target_endian = "little")
    {
        return false;
    }
    let [Some(y)] = n.outputs() else {
        return false;
    };
    let dtype = g.value(*y).dtype();
    if !matches!(dtype, DataType::Float16 | DataType::BFloat16)
        || !matches!(n.inputs().len(), 3 | 4)
    {
        return false;
    }
    let mut shapes = Vec::with_capacity(n.inputs().len());
    let mut types = Vec::with_capacity(n.inputs().len());
    for id in n.input_values() {
        let port = g.value(id);
        let Some(shape) = port.tensor_shape() else {
            return false;
        };
        shapes.push(shape.clone());
        types.push(port.dtype());
    }
    types.first() == Some(&dtype)
        && crate::rotary::admit_dynamic(n, g.effective_opset(n).unwrap_or(0), &shapes, &types)
            .is_ok()
}

pub(super) fn rotary_view(g: &Graph, n: &Node) -> Option<(ValueId, ValueId)> {
    if n.op_type != "Transpose" || n.attr("perm")?.as_ints()? != [0, 2, 1, 3] {
        return None;
    }
    let [Some(y)] = n.outputs() else {
        return None;
    };
    let [(consumer, 0)] = g.uses(*y)[..] else {
        return None;
    };
    if g.outputs().contains(y) || !packed_rotary(g, g.node(consumer)) {
        return None;
    }
    permutation(g, n)?;
    Some((n.inputs()[0]?, *y))
}

/// Concatenate contiguous runs without treating the spare half of an odd
/// source as data. Inputs and output are always flat pairs of logical elements.
pub(super) fn concat(
    builder: &mut Builder,
    inputs: &[Value],
    shapes: &[Vec<usize>],
    axis: usize,
    shape: &[usize],
    output: Tensor,
) -> Result<Value> {
    let fail =
        || invalid("packed Concat needs positive extents and matching 32-bit addressable inputs");
    let count = nxrt_ir::checked_numel(shape)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(fail)?;
    if inputs.len() != shapes.len()
        || inputs.is_empty()
        || output.shape() != [1, 1, 1, count.div_ceil(2) as i32]
    {
        return Err(fail());
    }
    let width = shape[axis..].iter().product::<usize>();
    let mut names = Vec::new();
    let mut branches = String::new();
    let mut start = 0;
    for (slot, (input, dims)) in inputs.iter().zip(shapes).enumerate() {
        let size = nxrt_ir::checked_numel(dims)
            .filter(|&n| n > 0 && n <= count)
            .ok_or_else(fail)?;
        if input.shape() != [1, 1, 1, size.div_ceil(2) as i32] {
            return Err(fail());
        }
        let run = dims[axis..].iter().product::<usize>();
        let end = start + run;
        let name = format!("src{slot}");
        names.push(std::ffi::CString::new(name.as_str()).map_err(|_| fail())?);
        let raw = crate::region::word_cast_shader::half_bits(&name, "src");
        branches.push_str(&format!(
            r#"
      if (col >= {start} && col < {end}) {{
        int src = row * {run} + (col - {start});
        uint bits = {raw};
        pair |= bits << ucl::Convert<uint>(16 * part);
      }}
"#
        ));
        start = end;
    }
    if start != width {
        return Err(fail());
    }
    if inputs.len() == 1 {
        return Ok(inputs[0].clone());
    }
    let ports = names
        .iter()
        .map(|s| s.as_c_str())
        .zip(inputs)
        .collect::<Vec<_>>();
    repack(
        builder,
        &ports,
        output,
        count,
        &format!("int row = index / {width}; int col = index % {width}; {branches}"),
    )
}

pub(super) fn slice(
    builder: &mut Builder,
    input: &Value,
    shape: &[usize],
    expected: &[usize],
    plan: &[nxrt_ep_api::slice::SliceAxisPlan],
    output: Tensor,
) -> Result<Value> {
    let src = row_major_strides(shape)?;
    let dst = row_major_strides(expected)?;
    let count = expected.iter().product::<usize>();
    let fail = || {
        invalid("packed Slice needs in-bounds coordinates and flat half pairs matching both shapes")
    };
    if shape.len() != plan.len()
        || expected.len() != shape.len()
        || count == 0
        || input.shape() != [1, 1, 1, shape.iter().product::<usize>().div_ceil(2) as i32]
        || output.shape() != [1, 1, 1, count.div_ceil(2) as i32]
    {
        return Err(fail());
    }
    let mut code = String::from("int src = 0;");
    let mut identity = true;
    for (i, a) in plan.iter().enumerate() {
        let start = a.start;
        let step = if expected[i] == 1 { 0 } else { a.step };
        let last = start
            .checked_add(step.checked_mul(expected[i] as i64 - 1).ok_or_else(fail)?)
            .ok_or_else(fail)?;
        let range = 0..shape[i] as i64;
        if !range.contains(&start) || !range.contains(&last) {
            return Err(fail());
        }
        identity &= start == 0 && expected[i] == shape[i] && (expected[i] == 1 || step == 1);
        code.push_str(&format!(
            "src += ({start} + ((index / {}) % {}) * ({step})) * {};",
            dst[i], expected[i], src[i]
        ));
    }
    if identity {
        return Ok(input.clone());
    }
    let raw = crate::region::word_cast_shader::half_bits("data", "src");
    code.push_str(&format!(
        "uint bits = {raw}; pair |= bits << ucl::Convert<uint>(16 * part);"
    ));
    repack(builder, &[(c"data", input)], output, count, &code)
}

/// Append projected rows to a head-major attention cache. Fold the optional
/// sequence-first to head-major permutation into the mandatory output write.
pub(super) fn present(
    builder: &mut Builder,
    history: Option<&Value>,
    delta: &Value,
    shape: [usize; 4],
    keys: usize,
    sequence_first: bool,
    output: Tensor,
) -> Result<Value> {
    let fail = || {
        invalid(
            "packed Attention needs a head-major present matching past and current rows within 32-bit offsets",
        )
    };
    let [batch, heads, total, depth] = shape;
    let count = nxrt_ir::checked_numel(&shape)
        .filter(|&n| !shape.contains(&0) && n <= i32::MAX as usize)
        .ok_or_else(fail)?;
    let past = total.checked_sub(keys).ok_or_else(fail)?;
    let layout = |n: usize| [1, 1, 1, n.div_ceil(2) as i32];
    if keys == 0
        || output.shape() != layout(count)
        || delta.shape() != layout(batch * heads * keys * depth)
        || history.map(Value::shape) != (past > 0).then(|| layout(batch * heads * past * depth))
    {
        return Err(fail());
    }
    let transpose = sequence_first && keys > 1 && heads > 1;
    if past == 0 && !transpose {
        return Ok(delta.clone());
    }
    let mut ports = vec![(c"delta", delta)];
    let row = if transpose {
        format!("((head / {heads} * {keys} + (t - {past})) * {heads} + head % {heads})")
    } else {
        format!("(head * {keys} + (t - {past}))")
    };
    let mut body = format!(
        "int head = index / {depth} / {total}; int t = index / {depth} % {total}; int d = index % {depth};"
    );
    if let Some(history) = history {
        ports.push((c"history", history));
        let old = crate::region::word_cast_shader::half_bits("history", "src");
        body.push_str(&format!("if (t < {past}) {{ int src = (head * {past} + t) * {depth} + d; uint bits = {old}; pair |= bits << ucl::Convert<uint>(16 * part); }} else "));
    }
    let load = crate::region::word_cast_shader::half_bits("delta", "src");
    body.push_str(&format!("{{ int src = {row} * {depth} + d; uint bits = {load}; pair |= bits << ucl::Convert<uint>(16 * part); }}"));
    repack(builder, &ports, output, count, &body)
}

fn repack(
    builder: &mut Builder,
    ports: &[(&std::ffi::CStr, &Value)],
    output: Tensor,
    count: usize,
    branches: &str,
) -> Result<Value> {
    let grid = crate::region::builder::word_grid(count.div_ceil(2));
    let source = crate::packed_codecs::flat_program(
        grid,
        &[&format!(
            r#"
  int4 out_data = ucl::Init<int4>(0);
  for (int lane=0; lane<4; ++lane) {{
    uint pair = 0u;
    for (int part=0; part<2; ++part) {{
      int index = slice * 8 + lane * 2 + part;
      if (index >= {count}) continue;
      {branches}
    }}
    out_data[lane] = ucl::Reinterpret<uint, int>(pair);
  }}
  args.output.Write(out_data, 0, 0, slice);
}}
"#
        )],
    );
    // SAFETY: Callers validate source bounds and packed output size.
    // Each thread writes one distinct four-word slice, skipping padding.
    let results = unsafe {
        builder.shader(
            &source,
            ports,
            &[(c"output", output)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    Ok(results[0].clone())
}

pub(super) fn transpose(
    g: &Graph,
    n: &Node,
    builder: &mut Builder,
    inputs: &[Value],
    output: ValueId,
) -> Result<Value> {
    let fail = || {
        unsupported(
            n,
            "expected a bijective packed Transpose with matching shapes and 32-bit element offsets",
        )
    };
    let [x] = inputs else {
        return Err(fail());
    };
    let perm = permutation(g, n).ok_or_else(fail)?;
    let a = logical_shape(g, n.inputs()[0].ok_or_else(fail)?)?;
    let b = logical_shape(g, output)?;
    if perm
        .iter()
        .copied()
        .filter(|&axis| a[axis] != 1)
        .is_sorted()
    {
        return Ok(x.clone());
    }
    let count = nxrt_ir::checked_numel(&a)
        .filter(|&v| v > 0 && v <= i32::MAX as usize)
        .ok_or_else(fail)?;
    let elem = if g.value(output).dtype() == DataType::Float8E4M3FN {
        "uchar"
    } else {
        "ushort"
    };
    let expected = tensor(g, output)?;
    if x.shape() != expected.shape() {
        return Err(fail());
    }
    let strides = row_major_strides(&a)?;
    let mut map = String::new();
    for (axis, step) in perm.into_iter().zip(row_major_strides(&b)?) {
        let stride = strides[axis];
        map.push_str(&format!(
            "  src += (rem / {step}u) * {stride}u; rem %= {step}u;\n"
        ));
    }
    let pad = if elem == "ushort" && count % 2 == 1 {
        format!("if (i==0) dst[{count}]=0;")
    } else {
        String::new()
    };
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  uint i = ucl::GetGlobalId<0>();
  if (i >= {count}u) return;
  device const {elem}* data = reinterpret_cast<device const {elem}*>(args.input.GetHandle());
  device {elem}* dst = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  uint rem=i, src=0;
{map}
  dst[i]=data[src];
  {pad}
}}
"#
    );
    // SAFETY: Validated permutation and strides map every logical lane to one
    // input lane. The final odd half shares its allocated word with padding.
    let values = unsafe {
        builder.shader(
            &code,
            &[(c"input", x)],
            &[(c"output", expected)],
            Some([count as u32, 1, 1]),
            None,
        )
    }?;
    Ok(values[0].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, static_shape};

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_slice_handles_negative_steps_and_odd_tails() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_value(dtype, static_shape([3, 5]));
            let y = g.create_value(dtype, static_shape([3, 3]));
            g.set_inputs(vec![x]);
            g.set_outputs(vec![y]);
            let mut inputs = vec![Some(x)];
            for v in [4i64, -6, 1, -2] {
                let id = g.create_value(DataType::Int64, static_shape([1]));
                g.set_initializer(
                    id,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(
                            DataType::Int64,
                            vec![1],
                            v.to_le_bytes().to_vec(),
                        )
                        .into(),
                    ),
                );
                inputs.push(Some(id));
            }
            g.insert_node(Node::new(NodeId(0), "Slice", inputs, vec![y]));
            crate::drift::tests::assert_single_shader(&g)?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_concat_lowers_odd_runs_without_float_intermediates() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let inputs = [1, 3, 5].map(|n| g.create_value(dtype, nxrt_ir::static_shape([3, n, 3])));
            let y = g.create_value(dtype, nxrt_ir::static_shape([3, 9, 3]));
            g.set_inputs(inputs.to_vec());
            g.set_outputs(vec![y]);
            let mut node = Node::new(
                NodeId(0),
                "Concat",
                inputs.into_iter().map(Some).collect(),
                vec![y],
            );
            node.attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(-2));
            g.insert_node(node);
            crate::drift::tests::assert_single_shader(&g)?;
        }
        Ok(())
    }

    fn direct_rotary(dtype: DataType) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([2, 3, 8]));
        let c = g.create_value(dtype, static_shape([2, 3, 2]));
        let s = g.create_value(dtype, static_shape([2, 3, 2]));
        let y = g.create_value(dtype, static_shape([2, 3, 8]));
        g.set_inputs(vec![x, c, s]);
        g.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "RotaryEmbedding",
            vec![Some(x), Some(c), Some(s)],
            vec![y],
        );
        node.attributes
            .insert("num_heads".into(), Attribute::Int(2));
        g.insert_node(node);
        g
    }

    #[test]
    fn preselected_half_rotary_checks_cache_geometry() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut g = direct_rotary(dtype);
            assert!(admits_source(&g));
            #[cfg(target_os = "macos")]
            crate::drift::tests::assert_single_shader(&g)?;
            let c = g.inputs()[1];
            let s = g.inputs()[2];
            g.value_mut(c).set_dtype(DataType::Float32);
            assert!(!admits_source(&g));
            g.value_mut(c).set_dtype(dtype);
            for id in [c, s] {
                g.value_mut(id).set_shape(static_shape([1, 6, 2]));
            }
            assert!(!admits_source(&g));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Metal backend"]
    fn metal_preselected_half_rotary_uses_each_batch_and_token() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let cpu = DeviceId::cpu();
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let encode = |v| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let kernel = prepare(backend.primitive_api.clone(), &direct_rotary(dtype))?;
            let x: [u16; 48] = std::array::from_fn(|i| encode((i % 8 + 1) as f32));
            let c = [encode(0.); 12];
            let s: [u16; 12] = std::array::from_fn(|i| encode((i + 1) as f32));
            let mut y = [0u16; 48];
            let cache = |v: &[u16]| {
                TensorView::new(
                    DevicePtr(v.as_ptr().cast()),
                    dtype,
                    &[2, 3, 2],
                    &[6, 2, 1],
                    cpu,
                )
            };
            kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(x.as_ptr().cast()),
                        dtype,
                        &[2, 3, 8],
                        &[24, 8, 1],
                        cpu,
                    ),
                    cache(&c),
                    cache(&s),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(y.as_mut_ptr().cast()),
                    dtype,
                    &[2, 3, 8],
                    &[24, 8, 1],
                    cpu,
                )],
            )?;
            for (i, value) in y.into_iter().enumerate() {
                let partner = ((i % 8) ^ 2) + 1;
                let factor = i / 8 * 2 + i % 2 + 1;
                let expected = (partner * factor) as f32;
                assert_eq!(
                    value,
                    encode(if i % 4 < 2 { -expected } else { expected }),
                    "{dtype:?} {i}"
                );
            }
        }
        Ok(())
    }

    fn graph(dtype: DataType, interleaved: bool, visible: bool) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([1, 3, 3, 7]));
        let t = g.create_value(dtype, static_shape([1, 3, 3, 7]));
        let y = g.create_value(dtype, static_shape([1, 3, 3, 7]));
        let c = g.create_value(dtype, static_shape([4, 3]));
        let s = g.create_value(dtype, static_shape([4, 3]));
        let p = g.create_value(DataType::Int64, static_shape([1, 3]));
        g.set_inputs(vec![x, c, s, p]);
        let mut perm = Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![t]);
        perm.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
        g.insert_node(perm);
        let mut rope = Node::new(
            NodeId(1),
            "RotaryEmbedding",
            vec![Some(t), Some(c), Some(s), Some(p)],
            vec![y],
        );
        rope.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(6));
        rope.attributes
            .insert("interleaved".into(), Attribute::Int(i64::from(interleaved)));
        g.insert_node(rope);
        g.set_outputs(if visible { vec![y, t] } else { vec![y] });
        g
    }

    #[test]
    fn indexed_rotary_only_folds_private_layouts() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for visible in [true, false] {
                let mut g = graph(dtype, false, visible);
                assert!(admits_source(&g));
                assert_eq!(rotary_view(&g, g.node(NodeId(0))).is_some(), !visible);
                g.node_mut(NodeId(0))
                    .attributes_mut()
                    .insert("perm".into(), Attribute::Ints(vec![0, 1, 1, 3]));
                assert!(!admits_source(&g));
            }
            let mut g = graph(dtype, true, false);
            let p = g.inputs()[3];
            g.value_mut(p).set_dtype(DataType::Int32);
            assert!(!admits_source(&g));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_layout_uses_one_shader_for_reshape_and_permutation() -> anyhow::Result<()> {
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float8E4M3FN,
        ] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_value(dtype, static_shape([2, 3, 4]));
            let t = g.create_value(dtype, static_shape([2, 12]));
            let y = g.create_value(dtype, static_shape([12, 2]));
            g.set_inputs(vec![x]);
            g.set_outputs(vec![y]);
            g.insert_node(Node::new(NodeId(0), "Flatten", vec![Some(x)], vec![t]));
            g.insert_node(Node::new(NodeId(1), "Transpose", vec![Some(t)], vec![y]));
            assert!(admits_source(&g));
            crate::drift::tests::assert_single_shader(&g)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Metal backend"]
    fn metal_direct_half_rotary_layout() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let cpu = DeviceId::cpu();
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let encode = |v| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let x: [u16; 63] = std::array::from_fn(|i| {
                if i % 7 == 6 {
                    0x7f81
                } else {
                    encode((i + 1) as f32)
                }
            });
            let cos = [encode(0.); 12];
            let sin: [u16; 12] = std::array::from_fn(|i| encode((i + 1) as f32 / 8.));
            for visible in [false, true] {
                for interleaved in [false, true] {
                    let g = graph(dtype, interleaved, visible);
                    let kernel = prepare(backend.primitive_api.clone(), &g)?;
                    for pos in [3_i64, -1, 4, 1_i64 << 32] {
                        let ids = [1_i64, pos, 0];
                        let mut y = [0xdead_u16; 64];
                        let mut t = [0xdead_u16; 64];
                        let mut outs = [&mut y, &mut t].map(|buf| {
                            TensorMut::new(
                                DevicePtrMut(buf.as_mut_ptr().cast()),
                                dtype,
                                &[1, 3, 3, 7],
                                &[63, 21, 7, 1],
                                cpu,
                            )
                        });
                        let result = kernel.execute(
                            &[
                                TensorView::new(
                                    DevicePtr(x.as_ptr().cast()),
                                    dtype,
                                    &[1, 3, 3, 7],
                                    &[63, 21, 7, 1],
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(cos.as_ptr().cast()),
                                    dtype,
                                    &[4, 3],
                                    &[3, 1],
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(sin.as_ptr().cast()),
                                    dtype,
                                    &[4, 3],
                                    &[3, 1],
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(ids.as_ptr().cast()),
                                    DataType::Int64,
                                    &[1, 3],
                                    &[3, 1],
                                    cpu,
                                ),
                            ],
                            &mut outs[..1 + usize::from(visible)],
                        );
                        if pos != 3 {
                            assert!(result.unwrap_err().to_string().contains("rotary cache"));
                            continue;
                        }
                        result?;
                        assert_eq!(y[63], 0xdead);
                        assert_eq!(t[63], 0xdead);
                        for i in 0..63 {
                            let (head, seq, d) = (i / 21, (i / 7) % 3, i % 7);
                            let base = (seq * 3 + head) * 7;
                            if visible {
                                assert_eq!(t[i], x[base + d]);
                            }
                            if d == 6 {
                                assert_eq!(y[i], x[base + d]);
                                continue;
                            }
                            let (other, high, pair) = if interleaved {
                                (d ^ 1, d % 2 == 1, d / 2)
                            } else {
                                ((d + 3) % 6, d >= 3, d % 3)
                            };
                            let value = (base + other + 1) as f32
                                * (ids[seq] as usize * 3 + pair + 1) as f32
                                / 8.;
                            assert_eq!(
                                y[i],
                                encode(if high { value } else { -value }),
                                "{dtype:?} {i} {visible} {interleaved}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
