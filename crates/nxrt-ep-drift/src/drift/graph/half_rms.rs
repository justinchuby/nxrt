//! Last-axis RMS normalization directly over native half-precision buffers.
use super::*;

pub(super) fn epsilon(g: &Graph, node: &Node) -> Option<f32> {
    let ([Some(x), Some(scale)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let [x, scale, y] = [x, scale, y].map(|&id| g.value(id));
    let shape = x.tensor_shape()?;
    let [channels] = scale.tensor_shape()?.as_slice() else {
        return None;
    };
    let width = channels.as_static()?;
    let output = y.tensor_shape()?;
    if !cfg!(target_endian = "little")
        || node.has_runtime_artifact()
        || !node.overload.is_empty()
        || !matches!(x.dtype(), DataType::Float16 | DataType::BFloat16)
        || x.dtype() != scale.dtype()
        || x.dtype() != y.dtype()
        || width == 0
        || shape.iter().any(|d| d.as_static() == Some(0))
        || shape.last()?.as_static().is_some_and(|n| n != width)
        || output.len() != shape.len()
        || output
            .iter()
            .zip(shape)
            .any(|(a, b)| matches!((a.as_static(), b.as_static()), (Some(m), Some(n)) if m != n))
    {
        return None;
    }
    crate::layer_normalization::Spec::last_axis_rms_epsilon(
        node,
        g.effective_opset(node)?,
        shape.len(),
    )
}

pub(super) fn emit(
    g: &Graph,
    node: &Node,
    inputs: &[Value],
    builder: &mut Builder,
    subgroup: bool,
    epsilon: f32,
) -> Result<Value> {
    let fail = || {
        unsupported(
            node,
            "expected packed FP16 or BF16 rows and a matching last-axis scale vector within 32-bit indexing limits",
        )
    };
    let ([x, scale], [Some(input), Some(weight)], [Some(output)]) =
        (inputs, node.inputs(), node.outputs())
    else {
        return Err(fail());
    };
    let shape = logical_shape(g, *input)?;
    let width = *shape.last().ok_or_else(fail)?;
    let count = nxrt_ir::checked_numel(&shape)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(fail)?;
    if shape != logical_shape(g, *output)?
        || logical_shape(g, *weight)? != [width]
        || x.shape() != [1, 1, 1, count.div_ceil(2) as i32]
        || scale.shape() != [1, 1, 1, width.div_ceil(2) as i32]
    {
        return Err(fail());
    }
    let elem = if g.value(*input).dtype() == DataType::Float16 {
        "half"
    } else {
        "bfloat"
    };
    let rows = count / width;
    let parallel = subgroup && builder.supports_x_workgroup(32)?;
    let lanes = if parallel { 32 } else { 1 };
    let reduce = if parallel { "sum = simd_sum(sum);" } else { "" };
    let padding = if count % 2 == 1 {
        format!("if (row == 0 && lane == 0) out[{count}] = {elem}(0);")
    } else {
        String::new()
    };
    // ONNX rounds the normalized value to the scale type before multiplying.
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  device const {elem}* x = reinterpret_cast<device const {elem}*>(args.input.GetHandle());
  device const {elem}* w = reinterpret_cast<device const {elem}*>(args.scale.GetHandle());
  device {elem}* out = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  uint row = ucl::GetGroupId<1>();
  uint lane = ucl::GetLocalId<0>();
  uint base = row * {width}u;
  float sum = 0.0f;
  for (uint i = lane; i < {width}u; i += {lanes}u) {{
    float v = float(x[base+i]);
    sum = fma(v, v, sum);
  }}
  {reduce}
  float rms = sqrt(sum / float({width}) + ucl::Reinterpret<uint, float>({bits}u));
  for (uint i = lane; i < {width}u; i += {lanes}u) {{
    {elem} normalized = {elem}(float(x[base+i]) / rms);
    out[base+i] = {elem}(float(normalized) * float(w[i]));
  }}
  {padding}
}}
"#,
        bits = epsilon.to_bits()
    );
    // SAFETY: Each group owns one checked row. Lane zero initializes the
    // single spare half in the last word for odd element counts.
    let values = unsafe {
        builder.shader(
            &source,
            &[(c"input", x), (c"scale", scale)],
            &[(c"output", tensor(g, *output)?)],
            Some([lanes, rows as u32, 1]),
            Some([lanes, 1, 1]),
        )
    }?;
    Ok(values[0].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, Dim, SymbolId, compute_contiguous_strides, static_shape};

    fn graph(dtype: DataType, width: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let mut shape = static_shape([1, 1, width]);
        shape[1] = Dim::Symbolic(SymbolId(0));
        let x = g.create_value(dtype, shape.clone());
        let w = g.create_value(dtype, static_shape([width]));
        let y = g.create_value(dtype, shape);
        let mut node = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(w)],
            vec![y],
        );
        node.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        g.set_inputs(vec![x, w]);
        g.set_outputs(vec![y]);
        g.insert_node(node);
        g
    }

    #[test]
    fn packed_rms_requires_matching_vector_and_float_stash() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let g = graph(dtype, 33);
            assert!(admits_source(&g));
            assert!(standalone_graph_op(&g, g.node(NodeId(0))));
            for (key, value) in [("axis", 1), ("stash_type", 10), ("stash_type", 16)] {
                let mut bad = g.clone();
                bad.node_mut(NodeId(0))
                    .attributes_mut()
                    .insert(key.into(), Attribute::Int(value));
                assert!(!admits_source(&bad));
                assert!(!standalone_graph_op(&bad, bad.node(NodeId(0))));
            }
            let mut bad = g.clone();
            bad.value_mut(g.inputs()[1]).set_shape(static_shape([32]));
            assert!(!admits_source(&bad));
            let mut mixed = g.clone();
            mixed.value_mut(g.inputs()[1]).set_dtype(DataType::Float32);
            assert!(!admits_source(&mixed));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_rms_lowers_as_one_shader() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for width in [7, 128, 2048] {
                let mut g = graph(dtype, width);
                for id in [g.inputs()[0], g.outputs()[0]] {
                    g.value_mut(id).set_shape(static_shape([1, 3, width]));
                }
                crate::drift::tests::assert_single_shader(&g)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Metal backend"]
    fn metal_direct_half_rms() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let fp16 = dtype == DataType::Float16;
            let encode = |x| {
                if fp16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    half::bf16::from_f32(x).to_bits()
                }
            };
            let decode = |x| {
                if fp16 {
                    half::f16::from_bits(x).to_f32()
                } else {
                    half::bf16::from_bits(x).to_f32()
                }
            };
            for width in [1, 7, 128, 2048] {
                let g = graph(dtype, width);
                let kernel =
                    prepare_graph_op(backend.primitive_api.clone(), &g, g.node(NodeId(0)))?;
                let w = (0..width)
                    .map(|i| encode((i % 11) as f32 / 8. - 0.5))
                    .collect::<Vec<_>>();
                for rows in [1, 0, 3, 8] {
                    let shape = [1, rows, width];
                    let strides = compute_contiguous_strides(&shape).unwrap();
                    let x = (0..rows * width)
                        .map(|i| encode(((i * 17 % 47) as f32 - 23.) / 8.))
                        .collect::<Vec<_>>();
                    let mut out = vec![0xdead_u16; x.len() + 1];
                    kernel.execute(
                        &[
                            TensorView::new(
                                DevicePtr(x.as_ptr().cast()),
                                dtype,
                                &shape,
                                &strides,
                                DeviceId::cpu(),
                            ),
                            TensorView::new(
                                DevicePtr(w.as_ptr().cast()),
                                dtype,
                                &[width],
                                &[1],
                                DeviceId::cpu(),
                            ),
                        ],
                        &mut [TensorMut::new(
                            DevicePtrMut(out.as_mut_ptr().cast()),
                            dtype,
                            &shape,
                            &strides,
                            DeviceId::cpu(),
                        )],
                    )?;
                    assert_eq!(out.pop(), Some(0xdead));
                    for (row, result) in x.chunks_exact(width).zip(out.chunks_exact(width)) {
                        let sum = row.iter().map(|&v| decode(v).powi(2)).sum::<f32>();
                        let rms = (sum / width as f32 + 1e-6).sqrt();
                        for (i, &v) in row.iter().enumerate() {
                            let expected = encode(decode(encode(decode(v) / rms)) * decode(w[i]));
                            assert_eq!(
                                decode(result[i]),
                                decode(expected),
                                "{dtype:?} {rows}x{width} column {i}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
