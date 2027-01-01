//! Decode unsigned groupwise affine weights in registers or threadgroup tiles.
//! The projection never materializes a full floating-point weight matrix.
use super::*;
use nxrt_ir::{
    affine_projection::{self, AffineEmbedding, AffineProjection},
    gemm::GemmGeometry,
};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Plan {
    pub embeddings: HashMap<NodeId, AffineEmbedding>,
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
        let scalar = |unpack: &Node, slot: usize| {
            constant_i64_tensor(g, unpack, slot, 0)
                .ok()?
                .first()
                .copied()
        };
        for node in g.nodes().values().filter(|n| n.op_type == "Add") {
            if let Some(p) =
                affine_projection::recognize_embedding(g, node, scalar, |id| captures.contains(&id))
                && matches!(p.bits, 2 | 4 | 8)
                && p.group_width.is_multiple_of(32 / p.bits)
            {
                plan.skip.extend(p.decoded);
                plan.embeddings.insert(node.id(), p);
                plan.words.insert(p.words);
            }
        }
        for node in g.nodes().values().filter(|n| n.op_type == "Gemm") {
            let Some(p) =
                affine_projection::recognize(g, node, scalar, |id| captures.contains(&id))
            else {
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
        g.value(id).dtype() == DataType::Uint32
            && !g.uses(id).is_empty()
            && !g.outputs().contains(&id)
            && g.uses(id).iter().all(|&(node, slot)| {
                (slot == 0 && self.words.contains(&id) && self.skip.contains(&node))
                    || (slot == 1
                        && matches!(
                            fixed::select(g, g.node(node)),
                            Some(fixed::Kernel::Embedding(_) | fixed::Kernel::Affine(_))
                        ))
            })
    }
}

pub(super) fn emit(
    g: &Graph,
    node: &Node,
    p: fixed::banks::Table,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    device: &ffi::NxrtDriftDeviceInfo,
    subgroup: bool,
) -> Result<Value> {
    let a = logical_shape(g, p.input)?;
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
    let ids = [p.input, p.words, p.scales, p.offsets];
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
    let ports = [c"x", c"words", c"scales", c"offsets"]
        .into_iter()
        .zip(&inputs)
        .collect::<Vec<_>>();
    let variant = ProjectionKernel::select(device, subgroup, rows, n, k, p.group_width);
    if variant == ProjectionKernel::Matrix {
        let source = matrix_shader(geo, p, elem);
        // SAFETY: one workgroup owns each 32x32 output tile. Bounds mask
        // both tails and the full depth tiles fit the validated input spans.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", tensor(g, p.output)?)],
                Some([128, rows.div_ceil(32) as u32, n.div_ceil(32) as u32]),
                Some([128, 1, 1]),
            )?
        };
        return Ok(result[0].clone());
    }
    let lanes = if variant == ProjectionKernel::Subgroup {
        32
    } else {
        1
    };
    let reduce = if lanes == 32 {
        "sum = simd_sum(sum);"
    } else {
        ""
    };
    let (tile, guaranteed) = projection_tile(rows);
    // A single-row dispatch needs no shared-prefix predicate.
    let live = if rows == 1 {
        format!("first + r < {rows}u")
    } else {
        format!("r < {guaranteed}u || first + r < {rows}u")
    };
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
    let multiply = rounded_product(elem);
    // Decode four adjacent weights once, then stream one packed activation
    // vector per live row. Keep each accumulator in depth order, including
    // both rounding points of the original low-precision Mul and Add.
    let src = format!(
        r#"
MAIN_FUNCTION($0) {{
  device const packed_ushort4* x = reinterpret_cast<device const packed_ushort4*>(args.x.GetHandle());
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
    for (uint v = 0; v < {per_word}u / 4u; ++v) {{
      float4 weights;
      for (uint d = 0; d < 4u; ++d) {{
        float code = float((word_bits >> ((4u*v+d) * {bits}u)) & {mask}u);
        {multiply}
        weights[d] = float({elem}(float(scaled) + offset));
      }}
      for (uint r = 0; r < {tile}u; ++r) {{
        if ({live}) {{
          uint start = ((first+r)*{k}u + j*{per_word}u) / 4u;
          float4 block = float4(as_type<{elem}4>(ushort4(x[start+v])));
          for (uint d = 0; d < 4u; ++d)
            acc[r] = fma(block[d], weights[d], acc[r]);
        }}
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

// Five accumulators let short blocks share a single weight traversal.
// Balance larger blocks so the shortest group defines a common live prefix
// (e.g. two groups of three instead of five rows followed by one).
fn projection_tile(rows: usize) -> (usize, usize) {
    let groups = rows.div_ceil(5);
    let tile = rows.div_ceil(groups);
    (tile, rows - (groups - 1) * tile)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectionKernel {
    Matrix,
    Subgroup,
    Scalar,
}

impl ProjectionKernel {
    fn select(
        device: &ffi::NxrtDriftDeviceInfo,
        subgroup: bool,
        rows: usize,
        cols: usize,
        depth: usize,
        group: usize,
    ) -> Self {
        use crate::drift::builder::supports_x;
        use ProjectionKernel::*;
        // Re-evaluate against the compiling device. The serialized table
        // describes the arithmetic, not the Metal workgroup or tile size.
        *nxrt_ep_api::registry::select_kernel(&[Matrix, Subgroup, Scalar], |candidate| {
            match candidate {
                Matrix => {
                    matrix_eligible(rows, cols, depth, group)
                        && device.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) != 0
                        && supports_x(device, 128)
                        && device.max_workgroup_bytes >= 1024 * 4
                }
                Subgroup => subgroup && supports_x(device, 32),
                Scalar => true,
            }
        })
        .expect("scalar projection has no tile requirements")
        .implementation
    }
}

fn matrix_eligible(rows: usize, cols: usize, depth: usize, group: usize) -> bool {
    // Each thread decodes eight consecutive values using one scale/offset.
    rows >= 8 && cols >= 8 && depth.is_multiple_of(32) && group.is_multiple_of(8)
}

// Unpack a K tile once for 32 activation rows. The two 16-bit operand
// tiles and the final FP32 accumulator store reuse the same 4 KiB slab.
fn matrix_shader(geo: GemmGeometry, p: fixed::banks::Table, elem: &str) -> String {
    let GemmGeometry {
        rows,
        n,
        k,
        elements,
        ..
    } = geo;
    let bits = p.bits;
    let per_word = 32 / bits;
    let mask = (1 << bits) - 1;
    let group_width = p.group_width;
    let multiply = rounded_product(elem);
    let pad = if elements % 2 == 1 {
        format!("if (index == {}) y[{elements}] = {elem}(0);", elements - 1)
    } else {
        String::new()
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  device const {elem}* x = reinterpret_cast<device const {elem}*>(args.x.GetHandle());
  device const uint* w = reinterpret_cast<device const uint*>(args.words.GetHandle());
  device const {elem}* scales = reinterpret_cast<device const {elem}*>(args.scales.GetHandle());
  device const {elem}* offsets = reinterpret_cast<device const {elem}*>(args.offsets.GetHandle());
  device {elem}* y = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  threadgroup float slab[1024];
  threadgroup {elem}* a = reinterpret_cast<threadgroup {elem}*>(slab);
  threadgroup {elem}* b = a + 1024;
  uint tid = ucl::GetLocalId<0>();
  uint row0 = ucl::GetGroupId<1>() * 32u, col0 = ucl::GetGroupId<2>() * 32u;
  uint row = row0 + tid / 4u, col = col0 + tid / 4u;
  auto lhs = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(32, 32));
  auto rhs = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto acc = mm.get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
  for (int i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }}
  for (uint base = 0; base < {k}u; base += 32u) {{
    uint j = base + (tid % 4u) * 8u;
    uint start = col * {k}u + j;
    uint group = start / {group_width}u;
    float scale = col < {n}u ? float(scales[group]) : 0.0f;
    float offset = col < {n}u ? float(offsets[group]) : 0.0f;
    #pragma unroll
    for (uint d = 0; d < 8; ++d) {{
      uint pos = start + d;
      uint packed = col < {n}u ? w[pos / {per_word}u] : 0u;
      float code = float((packed >> ((pos % {per_word}u) * {bits}u)) & {mask}u);
      {multiply}
      b[tid * 8u + d] = {elem}(float(scaled) + offset);
      a[tid * 8u + d] = row < {rows}u ? x[row * {k}u + j + d] : {elem}(0);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(lhs, rhs, acc);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  auto dst = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  acc.store(dst);
  ucl::SyncThreads<WorkGroup, Local>();
  for (uint i = tid; i < 1024; i += 128) {{
    uint r = row0 + i / 32u, c = col0 + i % 32u;
    if (r < {rows}u && c < {n}u) {{
      uint index = r * {n}u + c;
      y[index] = {elem}(slab[i]);
      {pad}
    }}
  }}
}}
"#
    )
}

fn rounded_product(elem: &str) -> &'static str {
    // Metal fast math can contract the low-precision product and offset.
    // Materialize the round-to-nearest-even boundary before applying Add.
    if elem == "bfloat" {
        r#"ushort raw = as_type<ushort>(bfloat(code * scale));
           bfloat scaled = as_type<bfloat>(ushort((raw & 0x7fffu) > 0x7f80u ? 0x7fc0u : raw));"#
    } else {
        r#"ushort raw = as_type<ushort>(half(code * scale));
           half scaled = as_type<half>(ushort((raw & 0x7fffu) > 0x7c00u ? 0x7e00u : raw));"#
    }
}

pub(super) fn emit_embedding(
    g: &Graph,
    node: &Node,
    p: fixed::banks::Table,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
) -> Result<(Value, Value)> {
    let shape = logical_shape(g, p.input)?;
    let count = nxrt_ir::checked_numel(&shape)
        .ok_or_else(|| unsupported(node, "overflow in embedding index count"))?;
    let width = p.group_width * p.groups;
    let rows = p.rows;
    if count == 0
        || [count, rows]
            .iter()
            .any(|r| r.checked_mul(width).is_none_or(|n| n > i32::MAX as usize))
    {
        return Err(unsupported(
            node,
            "affine lookup requires nonempty input within signed indexing limits",
        ));
    }
    let ids = [p.words, p.scales, p.offsets, p.input];
    let mut inputs = ids
        .into_iter()
        .map(|id| bind_value(g, builder, values, id))
        .collect::<Result<Vec<_>>>()?;
    for (&id, v) in ids[..3].iter().zip(&inputs) {
        if v.shape() != tensor(g, id)?.shape() {
            return Err(unsupported(
                node,
                "affine lookup requires flat table storage",
            ));
        }
    }
    inputs[3] = builder.reshape(&inputs[3], [1, 1, 1, (count * 2) as i32])?;
    let elem = if g.value(p.output).dtype() == DataType::Float16 {
        "half"
    } else {
        "bfloat"
    };
    let bits = p.bits;
    let per_word = 32 / bits;
    let mask = (1 << bits) - 1;
    let words = width / per_word;
    let group_words = p.group_width / per_word;
    let multiply = rounded_product(elem);
    let src = format!(
        r#"
MAIN_FUNCTION($0) {{
  uint j=ucl::GetGlobalId<0>(), row=ucl::GetGlobalId<1>();
  if (j >= {words}u || row >= {count}u) return;
  int4 pair=args.indices.Read(0,0,row/2);
  uint lane=(row%2)*2;
  int index=pair[lane];
  bool valid=pair[lane+1]==(index<0 ? -1 : 0) && index>=-{rows} && index<{rows};
  if (j==0) args.failed.Write(ucl::Init<float4>(valid ? 0.0f : 1.0f),row,0,0);
  if (!valid) index=0;
  if (index<0) index+={rows};
  uint pos=uint(index)*{words}u+j;
  uint word_bits=reinterpret_cast<device const uint*>(args.words.GetHandle())[pos];
  float scale=float(reinterpret_cast<device const {elem}*>(args.scales.GetHandle())[pos/{group_words}u]);
  float offset=float(reinterpret_cast<device const {elem}*>(args.offsets.GetHandle())[pos/{group_words}u]);
  device {elem}* y=reinterpret_cast<device {elem}*>(args.output.GetHandle());
  for (uint d=0;d<{per_word}u;++d) {{
    float code=float((word_bits>>(d*{bits}u))&{mask}u);
    {multiply}
    y[(row*{words}u+j)*{per_word}u+d]={elem}(float(scaled)+offset);
  }}
}}
"#
    );
    let ports = [c"words", c"scales", c"offsets", c"indices"]
        .into_iter()
        .zip(&inputs)
        .collect::<Vec<_>>();
    let status = Tensor::new([1, 1, count as i32, 1], Scalar::F32)?;
    // SAFETY: complete words partition each destination row. Invalid indices
    // select a safe row and propagate a failure through the graph status.
    let result = unsafe {
        builder.shader(
            &src,
            &ports,
            &[(c"output", tensor(g, p.output)?), (c"failed", status)],
            Some([words as u32, count as u32, 1]),
            None,
        )
    }?;
    let failure = builder.reduce(crate::drift::builder::Reduction::Max, &result[1], 1 << 2)?;
    Ok((result[0].clone(), failure))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, TensorData, static_shape};

    fn graph(dt: DataType, m: usize, bits: usize) -> Graph {
        projection(dt, m, 5, bits)
    }

    fn projection(dt: DataType, m: usize, n: usize, bits: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dt, static_shape([1, m, 192]));
        let words = g.create_value(DataType::Uint32, static_shape([n, 3, 64 * bits / 32]));
        let scales = g.create_value(dt, static_shape([n, 3, 1]));
        let offsets = g.create_value(dt, static_shape([n, 3, 1]));
        let count = g.create_value(DataType::Int64, vec![]);
        g.set_initializer(
            count,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], 64i64.to_le_bytes().to_vec()).into(),
            ),
        );
        let raw = g.create_value(DataType::Uint8, static_shape([n, 3, 64]));
        let [cast, scaled, sum] = [(); 3].map(|_| g.create_value(dt, static_shape([n, 3, 64])));
        let flat = g.create_value(dt, static_shape([n, 192]));
        let out = g.create_value(dt, static_shape([1, m, n]));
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

    fn embedding(dt: DataType, bits: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let ids = g.create_value(DataType::Int64, static_shape([1, 3]));
        let mut inputs = vec![ids];
        let mut gather = |dtype, width| {
            let table = g.create_value(dtype, static_shape([5, 2, width]));
            inputs.push(table);
            let selected = g.create_value(dtype, static_shape([1, 3, 2, width]));
            g.insert_node(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(table), Some(ids)],
                vec![selected],
            ));
            selected
        };
        let w = gather(DataType::Uint32, 64 * bits / 32);
        let scales = gather(dt, 1);
        let offsets = gather(dt, 1);
        g.set_inputs(inputs);
        let count = g.create_value(DataType::Int64, vec![]);
        g.set_initializer(
            count,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], 64i64.to_le_bytes().to_vec()).into(),
            ),
        );
        let raw = g.create_value(DataType::Uint8, static_shape([1, 3, 2, 64]));
        let [cast, scaled, out] = [(); 3].map(|_| g.create_value(dt, static_shape([1, 3, 2, 64])));
        for (op, args, value, attr) in [
            ("Unpack", vec![w, count], raw, Some(("bits", bits as i64))),
            (
                "Cast",
                vec![raw],
                cast,
                Some(("to", i64::from(dt.to_onnx()))),
            ),
            ("Mul", vec![cast, scales], scaled, None),
            ("Add", vec![scaled, offsets], out, None),
        ] {
            let mut node = Node::new(
                NodeId(0),
                op,
                args.into_iter().map(Some).collect(),
                vec![value],
            );
            if let Some((key, v)) = attr {
                node.attributes.insert(key.into(), Attribute::Int(v));
            }
            g.insert_node(node);
        }
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn affine_lookup_requires_private_gathers_over_identical_rows() {
        for bits in [2, 4, 8] {
            for dt in [DataType::Float16, DataType::BFloat16] {
                let g = embedding(dt, bits);
                assert!(admits_source(&g));
                let plan = Plan::find(&g);
                assert_eq!(plan.embeddings.len(), 1);
                assert_eq!(plan.skip.len(), 6);
                for id in plan.skip {
                    let mut exposed = g.clone();
                    exposed.add_output(g.node(id).outputs()[0].unwrap());
                    assert!(Plan::find(&exposed).embeddings.is_empty());
                }
                let mut mixed = g.clone();
                let other = mixed.create_value(DataType::Int64, static_shape([1, 3]));
                mixed.add_input(other);
                mixed.replace_input(NodeId(1), 1, Some(other));
                assert!(Plan::find(&mixed).embeddings.is_empty());
            }
        }
    }

    #[test]
    fn only_private_matching_unsigned_groups_are_fused() {
        for dt in [DataType::Float16, DataType::BFloat16] {
            for bits in [2, 4, 8] {
                let g = graph(dt, 1, bits);
                assert!(admits_source(&g) && admits_default_whole_partition(&g, true));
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

    #[test]
    fn projection_tiles_reuse_one_weight_traversal_for_short_blocks() {
        assert_eq!(projection_tile(5), (5, 5));
        assert_eq!(projection_tile(6), (3, 3));
        for rows in 1usize..=128 {
            let (tile, guaranteed) = projection_tile(rows);
            assert!((1..=5).contains(&tile));
            assert!((1..=tile).contains(&guaranteed));
            assert_eq!(rows.div_ceil(tile), rows.div_ceil(5));
            assert_eq!((rows.div_ceil(tile) - 1) * tile + guaranteed, rows);
        }
    }

    #[test]
    fn matrix_tiles_require_complete_depth_and_aligned_scale_groups() {
        assert!(!matrix_eligible(1, 128, 192, 64));
        assert!(!matrix_eligible(7, 128, 192, 64));
        assert!(!matrix_eligible(32, 7, 192, 64));
        assert!(!matrix_eligible(32, 128, 176, 16));
        assert!(!matrix_eligible(32, 128, 192, 12));
        assert!(matrix_eligible(8, 8, 192, 24));
        assert!(matrix_eligible(33, 37, 192, 64));
    }

    #[test]
    fn affine_projection_reselects_at_device_boundaries() {
        use ProjectionKernel::*;
        let mut info = ffi::NxrtDriftDeviceInfo {
            capabilities: u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS),
            subgroup_width: 32,
            max_threads_per_group: 128,
            max_group_size: [128, 1, 1],
            max_workgroup_bytes: 4096,
            max_buffer_arguments: 31,
        };
        let pick =
            |info: &ffi::NxrtDriftDeviceInfo| ProjectionKernel::select(info, true, 33, 37, 192, 64);
        assert_eq!(pick(&info), Matrix);
        info.max_workgroup_bytes -= 1;
        assert_eq!(pick(&info), Subgroup);
        info.max_workgroup_bytes += 1;
        info.max_threads_per_group = 127;
        assert_eq!(pick(&info), Subgroup);
        info.max_threads_per_group = 128;
        info.capabilities = 0;
        assert_eq!(pick(&info), Subgroup);
        info.max_group_size[0] = 31;
        assert_eq!(pick(&info), Scalar);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn one_shader_consumes_packed_words_for_decode_and_prefill() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for bits in [2, 4, 8] {
                for (rows, cols) in [(1, 5), (3, 7), (5, 9), (7, 5), (33, 37)] {
                    crate::drift::tests::assert_single_shader(&projection(
                        dtype, rows, cols, bits,
                    ))?;
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn check_narrow_output(
        kernel: &GraphKernel,
        inputs: &[TensorView],
        dtype: DataType,
        shape: &[usize],
        expected: Option<&[u16]>,
        label: &str,
        time_case: bool,
    ) -> anyhow::Result<()> {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        let count = shape.iter().product::<usize>();
        let strides = compute_contiguous_strides(shape).unwrap();
        #[cfg(feature = "fusion-ablation")]
        let runs = if time_case {
            super::replay::runs().unwrap_or(0)
        } else {
            0
        };
        #[cfg(not(feature = "fusion-ablation"))]
        let runs = 0usize;
        let warm = if runs > 0 {
            5
        } else if time_case {
            2
        } else {
            1
        };
        let mut samples = Vec::with_capacity(runs);
        let mut out = vec![0xdead_u16; count + 1];
        for i in 0..warm + runs {
            out.fill(0xdead);
            let mut outputs = [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                dtype,
                shape,
                &strides,
                DeviceId::cpu(),
            )];
            let start = std::time::Instant::now();
            let result = kernel.execute(inputs, &mut outputs);
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(out[count], 0xdead, "{label} wrote past the logical output");
            let Some(reference) = expected else {
                assert!(
                    matches!(result, Err(nxrt_ep_api::EpError::InvalidTensorData { .. })),
                    "{label} invalid IDs: {result:?}"
                );
                assert!(
                    out.iter().all(|&v| v == 0xdead),
                    "{label} published invalid output"
                );
                continue;
            };
            result?;
            assert_eq!(reference.len(), count);
            for (index, (&actual, &want)) in out.iter().zip(reference).enumerate() {
                assert_eq!(actual, want, "{label} trial {i} output {index}");
            }
            if i >= warm {
                samples.push(elapsed);
            }
        }
        if runs > 0 {
            samples.sort_unstable();
            let median = (samples[(runs - 1) / 2] + samples[runs / 2]) / 2;
            eprintln!(
                "drift-affine-ns {label} {runs} {median} {}",
                samples[(95 * runs).div_ceil(100) - 1]
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn affine_arms(
        api: &Api,
        g: Graph,
        call: &str,
        check: impl Fn(&Graph, &GraphKernel, &str) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let run = |device: Device, graph: &Graph, arm: &str| {
            let mut kernel = prepare_graph_kernel(
                device,
                graph,
                crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
                &[],
                None,
            )?;
            kernel.set_profile_constants(&[false, true, true, true])?;
            assert!(
                kernel.constants[1],
                "{call} {arm} must retain the packed bank"
            );
            check(graph, &kernel, arm)
        };
        #[cfg(feature = "fusion-ablation")]
        {
            super::replay::required(api, g, call, run)
        }
        #[cfg(not(feature = "fusion-ablation"))]
        {
            run(Device::open_device(api.clone(), 0)?, &g, "source")
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "additional numerical check with the native Drift Metal backend"]
    fn metal_affine_embedding() -> anyhow::Result<()> {
        use nxrt_ep_api::DevicePtr;
        use nxrt_ir::DeviceId;
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        for dt in [DataType::Float16, DataType::BFloat16] {
            let encode = |v: f32| {
                if dt == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            for bits in [2usize, 4, 8] {
                let per_word = 32 / bits;
                let code = |i: usize| ((i * 13 + i / 7) & ((1 << bits) - 1)) as u32;
                let mut w = vec![0u32; 10 * 64 / per_word];
                for i in 0..10 * 64 {
                    w[i / per_word] |= code(i) << ((i % per_word) * bits);
                }
                let scales = (0..10)
                    .map(|i| encode((i + 1) as f32 / 16.))
                    .collect::<Vec<_>>();
                let offsets = (0..10)
                    .map(|i| encode(-f32::from(i as u8)))
                    .collect::<Vec<_>>();
                let cpu = DeviceId::cpu();
                affine_arms(
                    &backend.primitive_api,
                    embedding(dt, bits),
                    "AffineEmbedding",
                    |_, kernel, arm| {
                        for first in [-1i64, 0, -5, 5, -6, 1 << 32, 1] {
                            let ids = [first, 2, 4];
                            let packed_shape = [5, 2, 64 / per_word];
                            let packed_strides =
                                [(128 / per_word) as i64, (64 / per_word) as i64, 1];
                            let feeds = [
                                TensorView::new(
                                    DevicePtr(ids.as_ptr().cast()),
                                    DataType::Int64,
                                    &[1, 3],
                                    &[3, 1],
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(w.as_ptr().cast()),
                                    DataType::Uint32,
                                    &packed_shape,
                                    &packed_strides,
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(scales.as_ptr().cast()),
                                    dt,
                                    &[5, 2, 1],
                                    &[2, 1, 1],
                                    cpu,
                                ),
                                TensorView::new(
                                    DevicePtr(offsets.as_ptr().cast()),
                                    dt,
                                    &[5, 2, 1],
                                    &[2, 1, 1],
                                    cpu,
                                ),
                            ];
                            let reference = (-5..5).contains(&first).then(|| {
                                (0..384)
                                    .map(|i| {
                                        let group =
                                            ids[i / 128].rem_euclid(5) as usize * 2 + i / 64 % 2;
                                        let scaled = encode(
                                            code(group * 64 + i % 64) as f32 * (group + 1) as f32
                                                / 16.,
                                        );
                                        let product = if dt == DataType::Float16 {
                                            half::f16::from_bits(scaled).to_f32()
                                        } else {
                                            half::bf16::from_bits(scaled).to_f32()
                                        };
                                        let expected = product - group as f32;
                                        encode(expected)
                                    })
                                    .collect::<Vec<_>>()
                            });
                            check_narrow_output(
                                kernel,
                                &feeds,
                                dt,
                                &[1, 3, 2, 64],
                                reference.as_deref(),
                                &format!("embedding {dt:?} {bits} {first} {arm}"),
                                first == -1,
                            )?;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "additional numerical check with the native Drift Metal backend"]
    fn metal_affine_projection() -> anyhow::Result<()> {
        use nxrt_ep_api::DevicePtr;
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
                // The non-dyadic scale cases distinguish ONNX Mul then Add
                // from a contracted multiply-add on both execution paths.
                for (m, n, denominator) in [
                    (1, 5, 64.),
                    (3, 7, 61.),
                    (5, 7, 61.),
                    (6, 5, 61.),
                    (7, 5, 61.),
                    (9, 5, 61.),
                    (33, 37, 64.),
                    (9, 17, 61.),
                ] {
                    let g = projection(dtype, m, n, bits);
                    let input = |i: usize| ((i * 7 % 11) as f32 - 5.) / 8.;
                    let code = |i: usize| ((i * 3 + i / 7) & ((1 << bits) - 1)) as u32;
                    let scale = |i: usize| round((i % 4 + 1) as f32 / denominator);
                    let offset = |i: usize| ((i % 7) as f32 - 3.) / 8.;
                    let x = (0..m * 192).map(|i| encode(input(i))).collect::<Vec<_>>();
                    let mut w = vec![0u32; n * 192 * bits / 32];
                    for i in 0..n * 192 {
                        w[i * bits / 32] |= code(i) << (i * bits % 32);
                    }
                    let scales = (0..n * 3).map(|i| encode(scale(i))).collect::<Vec<_>>();
                    let offsets = (0..n * 3).map(|i| encode(offset(i))).collect::<Vec<_>>();
                    let reference = (0..m * n)
                        .map(|i| {
                            let expected = (0..192)
                                .map(|k| {
                                    let j = i % n * 192 + k;
                                    let weight = round(
                                        round(code(j) as f32 * scale(j / 64)) + offset(j / 64),
                                    );
                                    input(i / n * 192 + k) * weight
                                })
                                .sum::<f32>();
                            encode(expected)
                        })
                        .collect::<Vec<_>>();
                    let ptrs = [
                        x.as_ptr().cast(),
                        w.as_ptr().cast(),
                        scales.as_ptr().cast(),
                        offsets.as_ptr().cast(),
                    ];
                    affine_arms(
                        &backend.primitive_api,
                        g,
                        "AffineProjection",
                        |g, kernel, arm| {
                            assert!(kernel.is_mapped_slot[1]);
                            let layouts = g
                                .inputs()
                                .iter()
                                .map(|id| {
                                    let shape = logical_shape(g, *id).unwrap();
                                    let strides = compute_contiguous_strides(&shape).unwrap();
                                    (shape, strides, g.value(*id).dtype())
                                })
                                .collect::<Vec<_>>();
                            let feeds = layouts
                                .iter()
                                .zip(ptrs)
                                .map(|((shape, strides, dt), ptr)| {
                                    TensorView::new(
                                        DevicePtr(ptr),
                                        *dt,
                                        shape,
                                        strides,
                                        DeviceId::cpu(),
                                    )
                                })
                                .collect::<Vec<_>>();
                            check_narrow_output(
                                kernel,
                                &feeds,
                                dtype,
                                &[1, m, n],
                                Some(&reference),
                                &format!("projection {dtype:?} {bits} {m}x{n} {arm}"),
                                true,
                            )
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}
