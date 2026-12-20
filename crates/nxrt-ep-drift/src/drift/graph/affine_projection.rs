//! Decode unsigned groupwise affine weights in registers. No floating weight
//! matrix or per-request staging buffer is needed for the projection.
use super::*;
use nxrt_ir::{
    affine_projection::{self, AffineProjection},
    gemm::GemmGeometry,
};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Plan {
    pub products: HashMap<NodeId, AffineProjection>,
    pub skip: HashSet<NodeId>,
    words: HashSet<ValueId>,
}

impl Plan {
    pub fn find(g: &Graph) -> Self {
        let mut plan = Self::default();
        if !cfg!(target_endian = "little") || !g.nodes().values().any(|n| n.op_type == "Unpack") {
            return plan;
        }
        let captures: HashSet<_> = g
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        for node in g.nodes().values().filter(|n| n.op_type == "Gemm") {
            let Some(p) = affine_projection::recognize(
                g,
                node,
                |unpack, slot| {
                    constant_i64_tensor(g, unpack, slot, 0)
                        .ok()?
                        .first()
                        .copied()
                },
                |id| captures.contains(&id),
            ) else {
                continue;
            };
            if !matches!(p.bits, 2 | 4 | 8)
                || !p.group_width.is_multiple_of(32 / p.bits)
                || half_projection::Projection::parse(g, node).is_none()
            {
                continue;
            }
            plan.skip.extend(p.decoded);
            plan.products.insert(node.id(), p);
            plan.words.insert(p.words);
        }
        plan
    }

    pub fn accepts_words(&self, g: &Graph, id: ValueId) -> bool {
        self.words.contains(&id)
            && !g.outputs().contains(&id)
            && g.uses(id)
                .iter()
                .all(|&(node, slot)| slot == 0 && self.skip.contains(&node))
    }
}

pub(super) fn emit(
    g: &Graph,
    node: &Node,
    p: AffineProjection,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    subgroup: bool,
) -> Result<Value> {
    let a = logical_shape(g, p.activation)?;
    let b = [p.rows, p.group_width * p.groups];
    let out = logical_shape(g, p.output)?;
    let geo = GemmGeometry::new(&a, &b, false, true, true).map_err(|e| unsupported(node, e))?;
    geo.validate_output(&a, &b, &out)
        .map_err(|e| unsupported(node, e))?;
    let GemmGeometry {
        rows,
        k,
        n,
        elements,
        ..
    } = geo;
    if rows == 0
        || [rows, n]
            .iter()
            .any(|r| r.checked_mul(k).is_none_or(|size| size > i32::MAX as usize))
        || elements > i32::MAX as usize
    {
        return Err(unsupported(
            node,
            "affine projection needs nonempty matrices within signed indexing limits",
        ));
    }
    let ids = [p.activation, p.words, p.scales, p.offsets];
    let inputs = ids
        .into_iter()
        .map(|id| bind_value(g, builder, values, id))
        .collect::<Result<Vec<_>>>()?;
    for (&id, value) in ids.iter().zip(&inputs) {
        if value.shape() != tensor(g, id)?.shape() {
            return Err(unsupported(
                node,
                "affine projection expects flat packed input storage",
            ));
        }
    }
    let elem = if g.value(p.output).dtype() == DataType::Float16 {
        "half"
    } else {
        "bfloat"
    };
    let lanes = if subgroup && builder.supports_x_workgroup(32)? {
        32
    } else {
        1
    };
    let reduce = if lanes == 32 {
        "sum = simd_sum(sum);"
    } else {
        ""
    };
    let tile = rows.min(4);
    let bits = p.bits;
    let per_word = 32 / bits;
    let words = k / per_word;
    let group_words = p.group_width / per_word;
    let mask = (1 << bits) - 1;
    let pad = if elements % 2 == 1 {
        format!("if (index == {}) y[{elements}] = {elem}(0);", elements - 1)
    } else {
        String::new()
    };
    // Metal fast math can contract float(bfloat(code * scale)) + offset.
    // Materialize the round-to-nearest-even boundary before applying Add.
    let multiply = if elem == "bfloat" {
        r#"uint raw = as_type<uint>(code * scale);
           uint rounded = (raw + 0x7fffu + ((raw >> 16) & 1u)) & 0xffff0000u;
           float scaled = as_type<float>((raw & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : rounded);"#
    } else {
        "half scaled = half(code * scale);"
    };
    let src = format!(
        r#"
MAIN_FUNCTION($0) {{
  device const {elem}* x = reinterpret_cast<device const {elem}*>(args.x.GetHandle());
  device const uint* w = reinterpret_cast<device const uint*>(args.words.GetHandle());
  device const {elem}* scales = reinterpret_cast<device const {elem}*>(args.scales.GetHandle());
  device const {elem}* offsets = reinterpret_cast<device const {elem}*>(args.offsets.GetHandle());
  device {elem}* y = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  uint lane = ucl::GetLocalId<0>();
  uint col = ucl::GetGroupId<1>();
  uint first = ucl::GetGroupId<2>() * {tile}u;
  float acc[{tile}] = {{0}};
  for (uint j = lane; j < {words}u; j += {lanes}u) {{
    uint word_bits = w[col * {words}u + j];
    uint group = (col * {words}u + j) / {group_words}u;
    float scale = float(scales[group]), offset = float(offsets[group]);
    for (uint d = 0; d < {per_word}u; ++d) {{
      float code = float((word_bits >> (d * {bits}u)) & {mask}u);
      {multiply}
      float weight = float({elem}(float(scaled) + offset));
      for (uint r = 0; r < {tile}u; ++r) {{
        if (first + r < {rows}u)
          acc[r] = fma(float(x[(first+r)*{k}u+j*{per_word}u+d]), weight, acc[r]);
      }}
    }}
  }}
  for (uint r = 0; r < {tile}u; ++r) {{
    float sum = acc[r];
    {reduce}
    if (lane == 0 && first+r < {rows}u) {{
      uint index = (first+r)*{n}u+col;
      y[index] = {elem}(sum);
      {pad}
    }}
  }}
}}
"#
    );
    let ports = [c"x", c"words", c"scales", c"offsets"]
        .into_iter()
        .zip(&inputs)
        .collect::<Vec<_>>();
    // SAFETY: validated full words and group sizes bound every load. A single
    // lane owns each output and initializes the last padding half when needed.
    let result = unsafe {
        builder.shader(
            &src,
            &ports,
            &[(c"output", tensor(g, p.output)?)],
            Some([lanes, n as u32, rows.div_ceil(tile) as u32]),
            Some([lanes, 1, 1]),
        )
    }?;
    Ok(result[0].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, TensorData, static_shape};

    fn graph(dt: DataType, m: usize, bits: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dt, static_shape([1, m, 192]));
        let words = g.create_value(DataType::Uint32, static_shape([5, 3, 64 * bits / 32]));
        let scales = g.create_value(dt, static_shape([5, 3, 1]));
        let offsets = g.create_value(dt, static_shape([5, 3, 1]));
        let count = g.create_value(DataType::Int64, vec![]);
        g.set_initializer(
            count,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], 64i64.to_le_bytes().to_vec()).into(),
            ),
        );
        let raw = g.create_value(DataType::Uint8, static_shape([5, 3, 64]));
        let [cast, scaled, sum] = [(); 3].map(|_| g.create_value(dt, static_shape([5, 3, 64])));
        let flat = g.create_value(dt, static_shape([5, 192]));
        let out = g.create_value(dt, static_shape([1, m, 5]));
        g.set_inputs(vec![x, words, scales, offsets]);
        g.set_outputs(vec![out]);
        for (op, args, value, attr) in [
            (
                "Unpack",
                vec![words, count],
                raw,
                Some(("bits", bits as i64)),
            ),
            (
                "Cast",
                vec![raw],
                cast,
                Some(("to", i64::from(dt.to_onnx()))),
            ),
            ("Mul", vec![cast, scales], scaled, None),
            ("Add", vec![scaled, offsets], sum, None),
            ("Flatten", vec![sum], flat, None),
            ("Gemm", vec![x, flat], out, Some(("transB", 1))),
        ] {
            let mut node = Node::new(
                NodeId(0),
                op,
                args.into_iter().map(Some).collect(),
                vec![value],
            );
            if let Some((key, val)) = attr {
                node.attributes.insert(key.into(), Attribute::Int(val));
            }
            g.insert_node(node);
        }
        g
    }

    #[test]
    fn only_private_matching_unsigned_groups_are_fused() {
        for dt in [DataType::Float16, DataType::BFloat16] {
            for bits in [2, 4, 8] {
                let g = graph(dt, 1, bits);
                assert!(admits_source(&g) && admits_default_whole_partition(&g));
                let plan = Plan::find(&g);
                assert_eq!(plan.skip.len(), 5);
                let p = plan.products[&NodeId(5)];
                assert_eq!((p.bits, p.rows, p.groups, p.group_width), (bits, 5, 3, 64));
                for id in p.decoded {
                    let mut exposed = g.clone();
                    exposed.add_output(g.node(id).outputs()[0].unwrap());
                    assert!(!admits_source(&exposed));
                }
                for (id, key, val) in [
                    (0, "axis", 0),
                    (0, "bits", 1),
                    (1, "to", 1),
                    (4, "axis", 2),
                    (5, "transB", 0),
                ] {
                    let mut bad = g.clone();
                    bad.node_mut(NodeId(id))
                        .attributes_mut()
                        .insert(key.into(), Attribute::Int(val));
                    assert!(!admits_source(&bad));
                }
                let mut truncated = g.clone();
                let count = g.node(NodeId(0)).inputs()[1].unwrap();
                truncated.set_initializer(
                    count,
                    WeightRef::Inline(
                        TensorData::from_raw(DataType::Int64, vec![], 63i64.to_le_bytes().to_vec())
                            .into(),
                    ),
                );
                assert!(Plan::find(&truncated).products.is_empty());
                let mut shared = g.clone();
                let duplicate = shared.create_value(dt, static_shape([5, 192]));
                shared.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![g.node(NodeId(4)).outputs()[0]],
                    vec![duplicate],
                ));
                assert!(Plan::find(&shared).products.is_empty());
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn one_shader_consumes_packed_words_for_decode_and_prefill() -> anyhow::Result<()> {
        for rows in [1, 7] {
            crate::drift::tests::assert_single_shader(&graph(DataType::BFloat16, rows, 4))?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "additional numerical check with the native Drift Metal backend"]
    fn metal_affine_projection() -> anyhow::Result<()> {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let encode = |v: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let round = |v: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_f32()
                } else {
                    half::bf16::from_f32(v).to_f32()
                }
            };
            for bits in [2, 4, 8] {
                for m in [1, 7] {
                    let g = graph(dtype, m, bits);
                    let mut kernel = prepare_graph_kernel(
                        Device::open_device(backend.primitive_api.clone(), 0)?,
                        &g,
                        crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
                        &[],
                        None,
                    )?;
                    kernel.set_profile_constants(&[false, true, true, true])?;
                    assert!(kernel.is_mapped_slot[1]);
                    let input = |i: usize| ((i * 7 % 11) as f32 - 5.) / 8.;
                    let code = |i: usize| ((i * 3 + i / 7) & ((1 << bits) - 1)) as u32;
                    let scale = |i: usize| (i % 4 + 1) as f32 / 64.;
                    let offset = |i: usize| ((i % 7) as f32 - 3.) / 8.;
                    let x = (0..m * 192).map(|i| encode(input(i))).collect::<Vec<_>>();
                    let mut w = vec![0u32; 5 * 192 * bits / 32];
                    for i in 0..5 * 192 {
                        w[i * bits / 32] |= code(i) << (i * bits % 32);
                    }
                    let scales = (0..15).map(|i| encode(scale(i))).collect::<Vec<_>>();
                    let offsets = (0..15).map(|i| encode(offset(i))).collect::<Vec<_>>();
                    let ptrs = [
                        x.as_ptr().cast(),
                        w.as_ptr().cast(),
                        scales.as_ptr().cast(),
                        offsets.as_ptr().cast(),
                    ];
                    let layouts = g
                        .inputs()
                        .iter()
                        .map(|id| {
                            let shape = logical_shape(&g, *id).unwrap();
                            let strides = compute_contiguous_strides(&shape).unwrap();
                            (shape, strides, g.value(*id).dtype())
                        })
                        .collect::<Vec<_>>();
                    let feeds = layouts
                        .iter()
                        .zip(ptrs)
                        .map(|((shape, strides, dt), ptr)| {
                            TensorView::new(DevicePtr(ptr), *dt, shape, strides, DeviceId::cpu())
                        })
                        .collect::<Vec<_>>();
                    for _ in 0..2 {
                        let mut out = vec![0xdead_u16; 5 * m + 1];
                        kernel.execute(
                            &feeds,
                            &mut [TensorMut::new(
                                DevicePtrMut(out.as_mut_ptr().cast()),
                                dtype,
                                &[1, m, 5],
                                &[(m * 5) as i64, 5, 1],
                                DeviceId::cpu(),
                            )],
                        )?;
                        for (i, &actual) in out[..m * 5].iter().enumerate() {
                            let expected = (0..192)
                                .map(|k| {
                                    let j = i % 5 * 192 + k;
                                    let weight = round(
                                        round(code(j) as f32 * scale(j / 64)) + offset(j / 64),
                                    );
                                    input(i / 5 * 192 + k) * weight
                                })
                                .sum::<f32>();
                            assert_eq!(
                                actual,
                                encode(expected),
                                "{dtype:?} {bits} bits m={m} output {i}"
                            );
                        }
                        assert_eq!(out[m * 5], 0xdead);
                    }
                }
            }
        }
        Ok(())
    }
}
