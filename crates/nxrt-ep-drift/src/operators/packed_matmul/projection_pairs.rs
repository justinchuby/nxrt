use super::*;

/// Fuse a single-row Q8_0 projection (`n = groups * 2 * half_width`) followed by
/// `Reshape([1,1,groups,2*half_width]) -> Slice(0..half_width) & Slice(half_width..2*half_width) [+ Sigmoid]`
/// into one zero-barrier 2-output Metal shader (QSA Q+gate fusion, -40 dispatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_split_gate(
    builder: &mut crate::drift::builder::Builder,
    matrix: &Matrix,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    groups: usize,
    half_width: usize,
    out0_shape: [i32; 4],
    out1_shape: [i32; 4],
    out1_flat: bool,
    apply_sigmoid: bool,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 split-gate requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 split-gate row count overflows"))?;
    let columns = groups * 2 * half_width;
    if matrix.weights != DataType::Uint8
        || rows != 1
        || matrix.k != depth
        || matrix.n != columns
        || !half_width.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 split-gate geometry mismatch"));
    }
    let blocks = depth / 32;
    let total_slices = columns / 4;
    let half_slices = half_width / 4;
    let group_slices = half_slices * 2;
    let sg_per_wg = if total_slices >= 4 && builder.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let gate_transform = if apply_sigmoid {
        r#"
      float4 ge = exp(-abs(result));
      result = select(ge / (1.0f + ge), 1.0f / (1.0f + ge), result >= 0.0f);"#
    } else {
        ""
    };
    let write_out1 = if out1_flat {
        format!("args.out1.Write(result, 0, 0, head * {half_slices} + (local_s - {half_slices}));")
    } else {
        format!("args.out1.Write(result, head, 0, local_s - {half_slices});")
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  int base_col = slice * 4;
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = part; block < {blocks}; block += 32) {{
    device const Q8Block& b0 = w0[block];
    device const Q8Block& b1 = w1[block];
    device const Q8Block& b2 = w2[block];
    device const Q8Block& b3 = w3[block];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(0, 0, block * 8 + word);
      d0 += dot(x, float4(b0.values[word]));
      d1 += dot(x, float4(b1.values[word]));
      d2 += dot(x, float4(b2.values[word]));
      d3 += dot(x, float4(b3.values[word]));
    }}
    t0 = fma(float(b0.scale), d0, t0);
    t1 = fma(float(b1.scale), d1, t1);
    t2 = fma(float(b2.scale), d2, t2);
    t3 = fma(float(b3.scale), d3, t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(r0, r1, r2, r3);
    int head = slice / {group_slices};
    int local_s = slice % {group_slices};
    if (local_s < {half_slices}) {{
      args.out0.Write(result, head, 0, local_s);
    }} else {{{gate_transform}
      {write_out1}
    }}
  }}
}}
"#
    );
    let out0_wire = Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?;
    let out1_wire = if out1_flat {
        Tensor::new([1, 1, 1, (groups * half_width) as i32], Scalar::F32)?
    } else {
        Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?
    };
    // SAFETY: validated Q8_0 weight extent and disjoint per-slice output writes.
    let res = unsafe {
        builder.shader(
            &source,
            &[(c"x", &act_wire), (c"weights", weights)],
            &[(c"out0", out0_wire), (c"out1", out1_wire)],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let o0 = builder.reshape(&res[0], out0_shape)?;
    let o1 = builder.reshape(&res[1], out1_shape)?;
    Ok((o0, o1))
}

/// Attach only the ports used by this specialization. Each term is read
/// after the full reduction, using the bank-local float4 slice index.
pub(super) fn pair_bias_ports<'a>(
    ports: &mut Vec<(&'static std::ffi::CStr, &'a crate::drift::builder::Value)>,
    biases: [Option<&'a crate::drift::builder::Value>; 2],
    widths: [usize; 2],
    slices: [&str; 2],
) -> Result<[String; 2]> {
    let mut terms = [String::new(), String::new()];
    for (i, port) in [c"bias_a", c"bias_b"].into_iter().enumerate() {
        if let Some(bias) = biases[i] {
            if bias.shape() != [1, 1, 1, widths[i] as i32] {
                return Err(invalid(
                    "paired projection bias must match its output channel width",
                ));
            }
            ports.push((port, bias));
            terms[i] = format!(
                " + args.{}.Read(0, 0, {})",
                port.to_string_lossy(),
                slices[i]
            );
        }
    }
    Ok(terms)
}

/// Fuse QSA `Q+gate` (`Q8SplitGate`) with paired `K+V` (`Q8KvPair`) sharing the
/// exact same single-row activation into one 4-output Q8_0 shader (`-10` dispatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_qkv_gate(
    builder: &mut crate::drift::builder::Builder,
    mq: &Matrix,
    mk: &Matrix,
    activation: &crate::drift::builder::Value,
    w_q: &crate::drift::builder::Value,
    w_k: &crate::drift::builder::Value,
    w_v: &crate::drift::builder::Value,
    input_shape: &[usize],
    groups: usize,
    half_width: usize,
    out_q_shape: [i32; 4],
    out_g_shape: [i32; 4],
    out_k_shape: [i32; 4],
    out_v_shape: [i32; 4],
    out_g_flat: bool,
    apply_sigmoid: bool,
    biases: [Option<&crate::drift::builder::Value>; 2],
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
)> {
    use crate::drift::builder::{Scalar, Tensor};

    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 QKV+gate requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 QKV+gate row count overflows"))?;
    let q_columns = groups * 2 * half_width;
    if rows != 1
        || mq.weights != DataType::Uint8
        || mk.weights != DataType::Uint8
        || mk.format != Some(Format::Q8_0)
        || mq.k != depth
        || mk.k != depth
        || mq.n != q_columns
        || !half_width.is_multiple_of(4)
        || !mk.n.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 QKV+gate geometry mismatch"));
    }
    let blocks = depth / 32;
    let q_slices = q_columns / 4;
    let kv_slices = mk.n / 4;
    let qk_slices = q_slices + kv_slices;
    let total_slices = q_slices + 2 * kv_slices;
    let half_slices = half_width / 4;
    let group_slices = half_slices * 2;
    let sg_per_wg = if total_slices >= 4 && builder.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let gate_transform = if apply_sigmoid {
        r#"
        float4 ge = exp(-abs(result));
        result = select(ge / (1.0f + ge), 1.0f / (1.0f + ge), result >= 0.0f);"#
    } else {
        ""
    };
    let write_out_g = if out_g_flat {
        format!("args.out_g.Write(result, 0, 0, head * {half_slices} + (local_s - {half_slices}));")
    } else {
        format!("args.out_g.Write(result, head, 0, local_s - {half_slices});")
    };
    let mut ports = vec![
        (c"x", &act_wire),
        (c"w_q", w_q),
        (c"w_k", w_k),
        (c"w_v", w_v),
    ];
    let [bias_a, bias_b] = pair_bias_ports(&mut ports, biases, [mk.n, mk.n], ["local_slice"; 2])?;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  device const Q8Block* weights;
  int local_slice;
  if (slice < {q_slices}) {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_q.GetHandle());
    local_slice = slice;
  }} else if (slice < {qk_slices}) {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_k.GetHandle());
    local_slice = slice - {q_slices};
  }} else {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_v.GetHandle());
    local_slice = slice - {qk_slices};
  }}
  int base_col = local_slice * 4;
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int s0 = block * 8 + w_lane * 2;
    float4 x0 = args.x.Read(0, 0, s0);
    float4 x1 = args.x.Read(0, 0, s0 + 1);
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(r0, r1, r2, r3);
    if (slice < {q_slices}) {{
      int head = slice / {group_slices};
      int local_s = slice % {group_slices};
      if (local_s < {half_slices}) {{
        args.out_q.Write(result, head, 0, local_s);
      }} else {{{gate_transform}
        {write_out_g}
      }}
    }} else if (slice < {qk_slices}) {{
      args.out_k.Write(result{bias_a}, 0, 0, local_slice);
    }} else {{
      args.out_v.Write(result{bias_b}, 0, 0, local_slice);
    }}
  }}
}}
"#
    );
    let oq_wire = Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?;
    let og_wire = if out_g_flat {
        Tensor::new([1, 1, 1, (groups * half_width) as i32], Scalar::F32)?
    } else {
        Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?
    };
    let kv_wire = Tensor::new([1, 1, 1, mk.n as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 weight extents and disjoint per-slice writes across 4 outputs.
    let res = unsafe {
        builder.shader(
            &source,
            &ports,
            &[
                (c"out_q", oq_wire),
                (c"out_g", og_wire),
                (c"out_k", kv_wire),
                (c"out_v", kv_wire),
            ],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oq = builder.reshape(&res[0], out_q_shape)?;
    let og = builder.reshape(&res[1], out_g_shape)?;
    let ok = builder.reshape(&res[2], out_k_shape)?;
    let ov = builder.reshape(&res[3], out_v_shape)?;
    Ok((oq, og, ok, ov))
}

/// Fuse two single-row Q8_0 projections sharing one activation and identical
/// `[n, k]` geometry (e.g. QSA K and V `[512, 2048]`) into one 2-output shader,
/// doubling slice occupancy and cutting dispatch count in half.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_kv_pair(
    builder: &mut crate::drift::builder::Builder,
    ma: &Matrix,
    activation: &crate::drift::builder::Value,
    weights_a: &crate::drift::builder::Value,
    weights_b: &crate::drift::builder::Value,
    input_shape: &[usize],
    out_a_shape: [i32; 4],
    out_b_shape: [i32; 4],
    biases: [Option<&crate::drift::builder::Value>; 2],
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 KV pair requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 KV pair row count overflows"))?;
    if rows != 1
        || ma.weights != DataType::Uint8
        || ma.format != Some(Format::Q8_0)
        || ma.k != depth
        || !ma.n.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 KV pair geometry mismatch"));
    }
    let columns = ma.n;
    let blocks = depth / 32;
    let half_slices = columns / 4;
    let total_slices = half_slices * 2;
    let sg_per_slice =
        if total_slices <= 256 && blocks >= 128 && builder.supports_x_workgroup(128)? {
            4usize
        } else if blocks >= 64 && builder.supports_x_workgroup(64)? {
            2usize
        } else {
            1usize
        };
    let stride = sg_per_slice * 32;
    let wg_threads = stride as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let mut ports = vec![
        (c"x", &act_wire),
        (c"weights_a", weights_a),
        (c"weights_b", weights_b),
    ];
    let [bias_a, bias_b] = pair_bias_ports(&mut ports, biases, [columns; 2], ["local_slice"; 2])?;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= {total_slices}) return;
  bool second = slice >= {half_slices};
  int local_slice = second ? slice - {half_slices} : slice;
  int base_col = local_slice * 4;
  device const Q8Block* weights = reinterpret_cast<device const Q8Block*>(
      second ? args.weights_b.GetHandle() : args.weights_a.GetHandle());
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = local; block < {blocks}; block += {stride}) {{
    device const Q8Block& b0 = w0[block];
    device const Q8Block& b1 = w1[block];
    device const Q8Block& b2 = w2[block];
    device const Q8Block& b3 = w3[block];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(0, 0, block * 8 + word);
      d0 += dot(x, float4(b0.values[word]));
      d1 += dot(x, float4(b1.values[word]));
      d2 += dot(x, float4(b2.values[word]));
      d3 += dot(x, float4(b3.values[word]));
    }}
    t0 = fma(float(b0.scale), d0, t0);
    t1 = fma(float(b1.scale), d1, t1);
    t2 = fma(float(b2.scale), d2, t2);
    t3 = fma(float(b3.scale), d3, t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    if (second) {{
      args.out_b.Write(sum{bias_b}, 0, 0, local_slice);
    }} else {{
      args.out_a.Write(sum{bias_a}, 0, 0, local_slice);
    }}
  }}
}}
"#
    );
    let wire = Tensor::new([1, 1, 1, columns as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 weight banks and disjoint per-slice output writes.
    let res = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"out_a", wire), (c"out_b", wire)],
            Some([wg_threads, 1, total_slices as u32]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oa = builder.reshape(&res[0], out_a_shape)?;
    let ob = builder.reshape(&res[1], out_b_shape)?;
    Ok((oa, ob))
}

/// Fuse a single-row Q8_0 projection (e.g. GDN `in_proj_qkvz` `[12288, 2048]`)
/// with a single-row BF16/F16 projection sharing the exact same activation
/// (e.g. GDN `in_proj_ba` `[64, 2048]`) into one 2-output shader, eliminating
/// the tiny low-occupancy BF16 dispatch (`-30` dispatches across 30 GDN layers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_half_pair(
    builder: &mut crate::drift::builder::Builder,
    mq: &Matrix,
    mh: &Matrix,
    activation: &crate::drift::builder::Value,
    q8_weights: &crate::drift::builder::Value,
    half_weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    out_q8_shape: [i32; 4],
    out_half_shape: [i32; 4],
    biases: [Option<&crate::drift::builder::Value>; 2],
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8+half pair requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8+half pair row count overflows"))?;
    if rows != 1
        || mq.weights != DataType::Uint8
        || !matches!(mh.weights, DataType::BFloat16 | DataType::Float16)
        || mq.k != depth
        || mh.k != depth
        || !mq.n.is_multiple_of(4)
        || !mh.n.is_multiple_of(4)
        || !depth.is_multiple_of(32)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8+half pair geometry mismatch"));
    }
    let blocks = depth / 32;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let q8_slices = mq.n / 4;
    let half_slices = mh.n / 4;
    let total_slices = q8_slices + half_slices;
    // Each subgroup owns its four columns. Smaller workgroups spread
    // narrow bank tails across more groups without splitting any dot.
    let sg_per_wg = if total_slices >= 2 && builder.supports_x_workgroup(64)? {
        2usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let widen = |v: &str| {
        if mh.weights == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen("ushort4(h0[idx2])");
    let w_b0 = widen("ushort4(h0[idx2 + 1])");
    let w_a1 = widen("ushort4(h1[idx2])");
    let w_b1 = widen("ushort4(h1[idx2 + 1])");
    let w_a2 = widen("ushort4(h2[idx2])");
    let w_b2 = widen("ushort4(h2[idx2 + 1])");
    let w_a3 = widen("ushort4(h3[idx2])");
    let w_b3 = widen("ushort4(h3[idx2 + 1])");
    let mut ports = vec![
        (c"x", &act_wire),
        (c"w_q8", q8_weights),
        (c"w_half", half_weights),
    ];
    let [bias_a, bias_b] = pair_bias_ports(&mut ports, biases, [mq.n, mh.n], ["slice", "hs"])?;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  if (slice < {q8_slices}) {{
    int b_lane = part >> 2;
    int w_lane = part & 3;
    int base_col = slice * 4;
    device const Q8Block* weights =
        reinterpret_cast<device const Q8Block*>(args.w_q8.GetHandle());
    device const Q8Block* w0 = weights + base_col * {blocks};
    device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
    device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
    device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int block = b_lane; block < {blocks}; block += 8) {{
      int s0 = block * 8 + w_lane * 2;
      float4 x0 = args.x.Read(0, 0, s0);
      float4 x1 = args.x.Read(0, 0, s0 + 1);
      device const Q8Block& b0 = w0[block];
      ushort4 u0 = ushort4(b0.values[w_lane]);
      t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
      device const Q8Block& b1 = w1[block];
      ushort4 u1 = ushort4(b1.values[w_lane]);
      t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
      device const Q8Block& b2 = w2[block];
      ushort4 u2 = ushort4(b2.values[w_lane]);
      t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
      device const Q8Block& b3 = w3[block];
      ushort4 u3 = ushort4(b3.values[w_lane]);
      t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
    }}
    float r0 = ucl::SubGroupReduceAdd(t0);
    float r1 = ucl::SubGroupReduceAdd(t1);
    float r2 = ucl::SubGroupReduceAdd(t2);
    float r3 = ucl::SubGroupReduceAdd(t3);
    if (part == 0) {{
      float4 out_val = float4(r0, r1, r2, r3);
      args.out_q8.Write(out_val{bias_a}, 0, 0, slice);
    }}
  }} else {{
    int hs = slice - {q8_slices};
    int base_col = hs * 4;
    device const packed_ushort4* hw =
        reinterpret_cast<device const packed_ushort4*>(args.w_half.GetHandle());
    device const packed_ushort4* h0 = hw + base_col * {vec4};
    device const packed_ushort4* h1 = hw + (base_col + 1) * {vec4};
    device const packed_ushort4* h2 = hw + (base_col + 2) * {vec4};
    device const packed_ushort4* h3 = hw + (base_col + 3) * {vec4};
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (int idx = part; idx < {vec8}; idx += 32) {{
      int idx2 = idx * 2;
      float4 xa = args.x.Read(0, 0, idx2);
      float4 xb = args.x.Read(0, 0, idx2 + 1);
      a0 = fma(xa, {w_a0}, fma(xb, {w_b0}, a0));
      a1 = fma(xa, {w_a1}, fma(xb, {w_b1}, a1));
      a2 = fma(xa, {w_a2}, fma(xb, {w_b2}, a2));
      a3 = fma(xa, {w_a3}, fma(xb, {w_b3}, a3));
    }}
    float r0 = ucl::SubGroupReduceAdd((a0.x + a0.y) + (a0.z + a0.w));
    float r1 = ucl::SubGroupReduceAdd((a1.x + a1.y) + (a1.z + a1.w));
    float r2 = ucl::SubGroupReduceAdd((a2.x + a2.y) + (a2.z + a2.w));
    float r3 = ucl::SubGroupReduceAdd((a3.x + a3.y) + (a3.z + a3.w));
    if (part == 0) {{
      float4 out_val = float4(r0, r1, r2, r3);
      args.out_half.Write(out_val{bias_b}, 0, 0, hs);
    }}
  }}
}}
"#
    );
    let oq_wire = Tensor::new([1, 1, 1, mq.n as i32], Scalar::F32)?;
    let oh_wire = Tensor::new([1, 1, 1, mh.n as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 and half weight extents and disjoint per-slice writes.
    let res = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"out_q8", oq_wire), (c"out_half", oh_wire)],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oq = builder.reshape(&res[0], out_q8_shape)?;
    let oh = builder.reshape(&res[1], out_half_shape)?;
    Ok((oq, oh))
}

pub(crate) fn short_subgroup_projection(columns: usize, blocks: usize, dot: &str) -> String {
    // One SIMD group writes a vec4. Give each of its four columns eight
    // adjacent lanes so independent columns execute in parallel.
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int column = slice * 4 + part / 8;
  int first_block = part % 8;
  const int last_block = {blocks};
  const int step = 8;
  float total = 0.0f;
  if (column < {columns}) {{
    {dot}
  }}
  total += ucl::SubGroupShuffleDown(total, 4u);
  total += ucl::SubGroupShuffleDown(total, 2u);
  total += ucl::SubGroupShuffleDown(total, 1u);
  float4 result;
  result.x = ucl::SubGroupBroadcast(total, 0u);
  result.y = ucl::SubGroupBroadcast(total, 8u);
  result.z = ucl::SubGroupBroadcast(total, 16u);
  result.w = ucl::SubGroupBroadcast(total, 24u);
  if (part == 0) args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(crate) fn subgroup_projection_mean(
    columns: usize,
    blocks: usize,
    groups: usize,
    dot: &str,
) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int group = part / 8;
  int first_block = part % 8;
  const int last_block = {blocks};
  const int step = 8;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= {columns}) continue;
    int column = group * {columns} + index;
    float total = 0.0f;
    if (group < {groups}) {{
      {dot}
    }}
    total += ucl::SubGroupShuffleDown(total, 4u);
    total += ucl::SubGroupShuffleDown(total, 2u);
    total += ucl::SubGroupShuffleDown(total, 1u);
    float weighted = 0.0f;
    if (first_block == 0 && group < {groups}) {{
      float e = exp(-abs(total));
      float gate = total >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
      weighted = gate * args.residual.Read(row, 0, column / 4)[column % 4];
    }}
    result[lane] = ucl::SubGroupReduceAdd(weighted) / {groups}.0f;
  }}
  if (part == 0) args.output.Write(result, row, 0, slice);
}}
"#
    )
}
