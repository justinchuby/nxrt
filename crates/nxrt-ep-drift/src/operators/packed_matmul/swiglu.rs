use super::*;

/// Emit a fused packed SwiGLU pair (`Swish(x @ W_gate^T) * (x @ W_up^T)`) in one
/// Metal dispatch, loading `x` once per block across both banks and four columns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_packed_swiglu(
    builder: &mut crate::drift::builder::Builder,
    matrix: &Matrix,
    activation: &crate::drift::builder::Value,
    gate_weights: &crate::drift::builder::Value,
    up_weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    output_shape: &[usize],
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let Some((&depth, prefix)) = input_shape.split_last() else {
        return Err(invalid("packed SwiGLU needs an activation channel axis"));
    };
    let rows = nxrt_ir::checked_numel(prefix)
        .ok_or_else(|| invalid("packed SwiGLU activation row count overflows"))?;
    let Some((&columns, out_prefix)) = output_shape.split_last() else {
        return Err(invalid("packed SwiGLU needs an output channel axis"));
    };
    let Some(format @ (Format::Q4_0 | Format::Q8_0)) = matrix.format else {
        return Err(invalid(format!(
            "packed SwiGLU gate has format {:?}. Use Q4_0 or Q8_0 for both banks",
            matrix.format
        )));
    };
    if matrix.weights != DataType::Uint8
        || matrix.n != columns
        || matrix.k != depth
        || prefix != out_prefix
        || rows == 0
        || rows > 8
    {
        return Err(invalid(format!(
            "packed SwiGLU requires matching Q4_0 or Q8_0 banks [{columns}, {depth}] and 1..=8 matching rows, got bank {:?} [{}, {}], input {input_shape:?}, output {output_shape:?}. Use separate projections for incompatible banks",
            matrix.format, matrix.n, matrix.k
        )));
    }
    let (block, _) = format.block();
    let blocks = depth / block;
    let slices = columns.div_ceil(4);
    let sg_per_slice = if slices >= 512 || blocks < 32 {
        1usize
    } else if slices < 256 && blocks >= 128 && builder.supports_x_workgroup(128)? {
        4
    } else if builder.supports_x_workgroup(64)? {
        2
    } else {
        1
    };
    let activation_wire = super::super::bhwc(&[rows, depth])
        .ok_or_else(|| invalid("activation exceeds GPU limits"))?;
    let output_wire =
        super::super::bhwc(&[rows, columns]).ok_or_else(|| invalid("output exceeds GPU limits"))?;
    let output_bhwc = super::super::bhwc(output_shape)
        .ok_or_else(|| invalid("output rank exceeds GPU limits"))?;
    let activation = builder.reshape(activation, activation_wire)?;
    let (grid, group, source) = if format == Format::Q4_0 {
        let groups = projection_subgroups(builder, Format::Q4_0, rows, slices)?;
        let threads = (groups * 32) as u32;
        (
            Some([threads, rows as u32, slices.div_ceil(groups) as u32]),
            Some([threads, 1, 1]),
            metal_q4_0_projection(columns, blocks, groups, true),
        )
    } else if rows >= 2 {
        if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            (
                Some([wg_threads, 1, slices.div_ceil(sg_per_wg) as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_swiglu_small_m(rows, columns, blocks, sg_per_wg, 1),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, 1, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_swiglu_small_m(rows, columns, blocks, 1, sg_per_slice),
            )
        }
    } else if sg_per_slice == 1 {
        let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
            4usize
        } else {
            1usize
        };
        let wg_threads = (sg_per_wg * 32) as u32;
        (
            Some([wg_threads, rows as u32, slices.div_ceil(sg_per_wg) as u32]),
            Some([wg_threads, 1, 1]),
            metal_q8_swiglu_4col(columns, blocks, sg_per_wg),
        )
    } else {
        let wg_threads = (sg_per_slice * 32) as u32;
        (
            Some([wg_threads, rows as u32, slices as u32]),
            Some([wg_threads, 1, 1]),
            metal_q8_swiglu_4col_split(columns, blocks, sg_per_slice),
        )
    };
    // SAFETY: gate and up packed bank extents and activation/output shapes were
    // validated above; every column index is clamped to `columns - 1`.
    let result = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &activation),
                (c"weights", gate_weights),
                (c"up_weights", up_weights),
            ],
            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
            grid,
            group,
        )
    }?;
    builder.reshape(&result[0], output_bhwc)
}

/// Fuse single-row Q8_0 SwiGLU with the wide and scalar FP32 projections
/// that consume the same activation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_swiglu_router(
    builder: &mut crate::drift::builder::Builder,
    matrix: &Matrix,
    activation: &crate::drift::builder::Value,
    gate_weights: &crate::drift::builder::Value,
    up_weights: &crate::drift::builder::Value,
    router_weights: &crate::drift::builder::Value,
    scalar_weights: &crate::drift::builder::Value,
    flat_router_weights: bool,
    direct_column: bool,
    input_shape: &[usize],
    swiglu_out_shape: &[usize],
    router_out_shape: [i32; 4],
    scalar_out_shape: [i32; 4],
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
)> {
    use crate::drift::builder::{Scalar, Tensor};
    let Some((&depth, prefix)) = input_shape.split_last() else {
        return Err(invalid("Q8 SwiGLU+router needs activation depth"));
    };
    let rows = nxrt_ir::checked_numel(prefix)
        .ok_or_else(|| invalid("Q8 SwiGLU+router row count overflows"))?;
    let Some((&columns, out_prefix)) = swiglu_out_shape.split_last() else {
        return Err(invalid("Q8 SwiGLU+router needs SwiGLU output channels"));
    };
    let router_cols = router_out_shape[3] as usize;
    if rows != 1
        || prefix != out_prefix
        || matrix.weights != DataType::Uint8
        || matrix.format != Some(Format::Q8_0)
        || matrix.n != columns
        || matrix.k != depth
        || !columns.is_multiple_of(4)
        || !router_cols.is_multiple_of(4)
        || !depth.is_multiple_of(32)
        || depth / 32 < 32
        || !builder.supports_x_workgroup(64)?
    {
        return Err(invalid("Q8 SwiGLU+router geometry mismatch"));
    }
    let blocks = depth / 32;
    let swiglu_slices = columns / 4;
    let router_slices = router_cols / 4;
    // Ordered dots need one SIMD group per slice, including the scalar.
    // The existing transposed pair uses both groups to reduce each slice.
    let router_wgs = if direct_column {
        (router_slices + 1).div_ceil(2)
    } else {
        router_slices + 1
    };
    let total_wgs = swiglu_slices + router_wgs;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let sw_out_wire = Tensor::new([1, 1, 1, columns as i32], Scalar::F32)?;
    let rt_out_wire = Tensor::new([1, 1, 1, router_cols as i32], Scalar::F32)?;
    let sc_out_wire = Tensor::new([1, 1, 1, 1], Scalar::F32)?;
    let sw_bhwc = super::super::bhwc(swiglu_out_shape)
        .ok_or_else(|| invalid("SwiGLU output exceeds GPU limits"))?;
    let read_router_col = |c: &str| {
        if flat_router_weights {
            format!("args.router_weights.Read(0, 0, {c} * inner_slices + k)")
        } else {
            format!("args.router_weights.Read({c}, 0, k)")
        }
    };
    let router = if direct_column {
        let body =
            crate::region::matmul_shader::ordered_router_body(router_slices, flat_router_weights);
        format!("    int slice = rslice * 2 + sg;\n{body}")
    } else {
        let rr0 = read_router_col("c0");
        let rr1 = read_router_col("c1");
        let rr2 = read_router_col("c2");
        let rr3 = read_router_col("c3");
        format!(
            r#"
    if (rslice == {router_slices}) {{
      float partial = 0.0f;
      for (int k = local; k < inner_slices; k += 64) {{
        float4 weight = args.scalar_weights.Read(0, 0, k);
        float4 x = args.x.Read(0, 0, k);
        partial += dot(weight, x);
      }}
      float s = ucl::SubGroupReduceAdd(partial);
      if (part == 0) pg[sg].x = s;
      ucl::SyncThreads<WorkGroup, Local>();
      if (local == 0) {{
        float sum = pg[0].x + pg[1].x;
        float gate_sig = 1.0f / (1.0f + exp(-sum));
        float4 gate_out = float4(gate_sig, 0.0f, 0.0f, 0.0f);
        args.out_scalar.Write(gate_out, 0, 0, 0);
      }}
    }} else {{
      int base_col = rslice * 4;
      int c0 = base_col;
      int c1 = min(base_col + 1, {router_cols} - 1);
      int c2 = min(base_col + 2, {router_cols} - 1);
      int c3 = min(base_col + 3, {router_cols} - 1);
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (int k = local; k < inner_slices; k += 64) {{
        float4 x = args.x.Read(0, 0, k);
        t0 += dot({rr0}, x);
        t1 += dot({rr1}, x);
        t2 += dot({rr2}, x);
        t3 += dot({rr3}, x);
      }}
      float r0 = ucl::SubGroupReduceAdd(t0);
      float r1 = ucl::SubGroupReduceAdd(t1);
      float r2 = ucl::SubGroupReduceAdd(t2);
      float r3 = ucl::SubGroupReduceAdd(t3);
      if (part == 0) pg[sg] = float4(r0, r1, r2, r3);
      ucl::SyncThreads<WorkGroup, Local>();
      if (local == 0) {{
        float4 sum = pg[0] + pg[1];
        args.out_router.Write(sum, 0, 0, rslice);
      }}
    }}
"#
        )
    };
    let projection = q8_swiglu_split_body(columns, blocks, 2);
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  threadgroup float4 pg[2];
  threadgroup float4 pu[2];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int group_id = ucl::GetGroupId<2>();
  if (group_id < {swiglu_slices}) {{
    int slice = group_id;
    int row = 0;
{projection}
  }} else {{
    int rslice = group_id - {swiglu_slices};
    int inner_slices = args.x.Slices();
{router}
  }}
}}
"#
    );
    // SAFETY: validated Q8_0 and FP32 weight extents and disjoint per-WG outputs.
    let res = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &act_wire),
                (c"weights", gate_weights),
                (c"up_weights", up_weights),
                (c"router_weights", router_weights),
                (c"scalar_weights", scalar_weights),
            ],
            &[
                (c"output", sw_out_wire),
                (c"out_router", rt_out_wire),
                (c"out_scalar", sc_out_wire),
            ],
            Some([64, 1, total_wgs as u32]),
            Some([64, 1, 1]),
        )
    }?;
    let o_sw = builder.reshape(&res[0], sw_bhwc)?;
    let o_rt = builder.reshape(&res[1], router_out_shape)?;
    let o_sc = builder.reshape(&res[2], scalar_out_shape)?;
    Ok((o_sw, o_rt, o_sc))
}

pub(super) fn metal_q8_swiglu_small_m(
    rows: usize,
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let swiglu = packed_shader::SWIGLU_LANE;
    if sg_per_slice == 1 {
        return format!(
            r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0[{rows}]; float g1[{rows}]; float g2[{rows}]; float g3[{rows}];
  float u0[{rows}]; float u1[{rows}]; float u2[{rows}]; float u3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    g0[r] = 0.0f; g1[r] = 0.0f; g2[r] = 0.0f; g3[r] = 0.0f;
    u0[r] = 0.0f; u1[r] = 0.0f; u2[r] = 0.0f; u3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int x_idx = block * 8 + w_lane * 2;
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, x_idx);
      float4 x1 = args.x.Read(r, 0, x_idx + 1);
      {{ device const Q8Block& b = wg[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g0[r]); }}
      {{ device const Q8Block& b = wg[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g1[r]); }}
      {{ device const Q8Block& b = wg[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g2[r]); }}
      {{ device const Q8Block& b = wg[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g3[r]); }}
      {{ device const Q8Block& b = wu[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u0[r]); }}
      {{ device const Q8Block& b = wu[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u1[r]); }}
      {{ device const Q8Block& b = wu[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u2[r]); }}
      {{ device const Q8Block& b = wu[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u3[r]); }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float rg0 = ucl::SubGroupReduceAdd(g0[r]);
    float rg1 = ucl::SubGroupReduceAdd(g1[r]);
    float rg2 = ucl::SubGroupReduceAdd(g2[r]);
    float rg3 = ucl::SubGroupReduceAdd(g3[r]);
    float ru0 = ucl::SubGroupReduceAdd(u0[r]);
    float ru1 = ucl::SubGroupReduceAdd(u1[r]);
    float ru2 = ucl::SubGroupReduceAdd(u2[r]);
    float ru3 = ucl::SubGroupReduceAdd(u3[r]);
    if (part == 0) {{
      float4 gv = float4(rg0, base_col + 1 < {columns} ? rg1 : 0.0f, base_col + 2 < {columns} ? rg2 : 0.0f, base_col + 3 < {columns} ? rg3 : 0.0f);
      float4 uv = float4(ru0, base_col + 1 < {columns} ? ru1 : 0.0f, base_col + 2 < {columns} ? ru2 : 0.0f, base_col + 3 < {columns} ? ru3 : 0.0f);
      float4 result = float4(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        float gate = gv[lane];
        float up = uv[lane];
        {swiglu}
      }}
      args.output.Write(result, r, 0, slice);
    }}
  }}
}}
"#
        );
    }
    let block_stride = sg_per_slice * 8;
    let partial_count = sg_per_slice * rows;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 pg[{partial_count}];
  threadgroup float4 pu[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0[{rows}]; float g1[{rows}]; float g2[{rows}]; float g3[{rows}];
  float u0[{rows}]; float u1[{rows}]; float u2[{rows}]; float u3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    g0[r] = 0.0f; g1[r] = 0.0f; g2[r] = 0.0f; g3[r] = 0.0f;
    u0[r] = 0.0f; u1[r] = 0.0f; u2[r] = 0.0f; u3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
    int x_idx = block * 8 + w_lane * 2;
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, x_idx);
      float4 x1 = args.x.Read(r, 0, x_idx + 1);
      {{ device const Q8Block& b = wg[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g0[r]); }}
      {{ device const Q8Block& b = wg[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g1[r]); }}
      {{ device const Q8Block& b = wg[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g2[r]); }}
      {{ device const Q8Block& b = wg[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g3[r]); }}
      {{ device const Q8Block& b = wu[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u0[r]); }}
      {{ device const Q8Block& b = wu[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u1[r]); }}
      {{ device const Q8Block& b = wu[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u2[r]); }}
      {{ device const Q8Block& b = wu[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u3[r]); }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float rg0 = ucl::SubGroupReduceAdd(g0[r]);
    float rg1 = ucl::SubGroupReduceAdd(g1[r]);
    float rg2 = ucl::SubGroupReduceAdd(g2[r]);
    float rg3 = ucl::SubGroupReduceAdd(g3[r]);
    float ru0 = ucl::SubGroupReduceAdd(u0[r]);
    float ru1 = ucl::SubGroupReduceAdd(u1[r]);
    float ru2 = ucl::SubGroupReduceAdd(u2[r]);
    float ru3 = ucl::SubGroupReduceAdd(u3[r]);
    if (part == 0) {{
      pg[r * {sg_per_slice} + sg] = float4(rg0, rg1, rg2, rg3);
      pu[r * {sg_per_slice} + sg] = float4(ru0, ru1, ru2, ru3);
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {rows}) {{
    int r = local;
    float4 gs = float4(0.0f);
    float4 us = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) {{
      gs += pg[r * {sg_per_slice} + s];
      us += pu[r * {sg_per_slice} + s];
    }}
    float4 gv = float4(gs.x, base_col + 1 < {columns} ? gs.y : 0.0f, base_col + 2 < {columns} ? gs.z : 0.0f, base_col + 3 < {columns} ? gs.w : 0.0f);
    float4 uv = float4(us.x, base_col + 1 < {columns} ? us.y : 0.0f, base_col + 2 < {columns} ? us.z : 0.0f, base_col + 3 < {columns} ? us.w : 0.0f);
    float4 result = float4(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gv[lane];
      float up = uv[lane];
      {swiglu}
    }}
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn metal_q8_swiglu_4col(columns: usize, blocks: usize, sg_per_wg: usize) -> String {
    let last_col = columns - 1;
    let swiglu = packed_shader::SWIGLU_LANE;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  for (int block = part; block < {blocks}; block += 32) {{
    device const Q8Block& bg0 = wg[c0 * {blocks} + block];
    device const Q8Block& bg1 = wg[c1 * {blocks} + block];
    device const Q8Block& bg2 = wg[c2 * {blocks} + block];
    device const Q8Block& bg3 = wg[c3 * {blocks} + block];
    device const Q8Block& bu0 = wu[c0 * {blocks} + block];
    device const Q8Block& bu1 = wu[c1 * {blocks} + block];
    device const Q8Block& bu2 = wu[c2 * {blocks} + block];
    device const Q8Block& bu3 = wu[c3 * {blocks} + block];
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(row, 0, block * 8 + word);
      dg0 += dot(x, float4(bg0.values[word]));
      dg1 += dot(x, float4(bg1.values[word]));
      dg2 += dot(x, float4(bg2.values[word]));
      dg3 += dot(x, float4(bg3.values[word]));
      du0 += dot(x, float4(bu0.values[word]));
      du1 += dot(x, float4(bu1.values[word]));
      du2 += dot(x, float4(bu2.values[word]));
      du3 += dot(x, float4(bu3.values[word]));
    }}
    g0 = fma(float(bg0.scale), dg0, g0);
    g1 = fma(float(bg1.scale), dg1, g1);
    g2 = fma(float(bg2.scale), dg2, g2);
    g3 = fma(float(bg3.scale), dg3, g3);
    u0 = fma(float(bu0.scale), du0, u0);
    u1 = fma(float(bu1.scale), du1, u1);
    u2 = fma(float(bu2.scale), du2, u2);
    u3 = fma(float(bu3.scale), du3, u3);
  }}
  float4 gs = float4(
      ucl::SubGroupReduceAdd(g0), ucl::SubGroupReduceAdd(g1),
      ucl::SubGroupReduceAdd(g2), ucl::SubGroupReduceAdd(g3));
  float4 us = float4(
      ucl::SubGroupReduceAdd(u0), ucl::SubGroupReduceAdd(u1),
      ucl::SubGroupReduceAdd(u2), ucl::SubGroupReduceAdd(u3));
  if (part == 0) {{
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gs[lane];
      float up = us[lane];
      {swiglu}
      if (base_col + lane >= {columns}) result[lane] = 0.0f;
    }}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn metal_q8_swiglu_4col_split(
    columns: usize,
    blocks: usize,
    sg_per_slice: usize,
) -> String {
    let projection = q8_swiglu_split_body(columns, blocks, sg_per_slice);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  threadgroup float4 pg[{sg_per_slice}];
  threadgroup float4 pu[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
{projection}
}}
"#
    )
}

// Keep the same block assignment, reduction order and activation when a
// router shares this dispatch with a split Q8 projection.
pub(super) fn q8_swiglu_split_body(columns: usize, blocks: usize, sg_per_slice: usize) -> String {
    let last_col = columns - 1;
    let stride = sg_per_slice * 32;
    let swiglu = packed_shader::SWIGLU_LANE;
    format!(
        r#"
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  for (int block = local; block < {blocks}; block += {stride}) {{
    device const Q8Block& bg0 = wg[c0 * {blocks} + block];
    device const Q8Block& bg1 = wg[c1 * {blocks} + block];
    device const Q8Block& bg2 = wg[c2 * {blocks} + block];
    device const Q8Block& bg3 = wg[c3 * {blocks} + block];
    device const Q8Block& bu0 = wu[c0 * {blocks} + block];
    device const Q8Block& bu1 = wu[c1 * {blocks} + block];
    device const Q8Block& bu2 = wu[c2 * {blocks} + block];
    device const Q8Block& bu3 = wu[c3 * {blocks} + block];
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(row, 0, block * 8 + word);
      dg0 += dot(x, float4(bg0.values[word]));
      dg1 += dot(x, float4(bg1.values[word]));
      dg2 += dot(x, float4(bg2.values[word]));
      dg3 += dot(x, float4(bg3.values[word]));
      du0 += dot(x, float4(bu0.values[word]));
      du1 += dot(x, float4(bu1.values[word]));
      du2 += dot(x, float4(bu2.values[word]));
      du3 += dot(x, float4(bu3.values[word]));
    }}
    g0 = fma(float(bg0.scale), dg0, g0);
    g1 = fma(float(bg1.scale), dg1, g1);
    g2 = fma(float(bg2.scale), dg2, g2);
    g3 = fma(float(bg3.scale), dg3, g3);
    u0 = fma(float(bu0.scale), du0, u0);
    u1 = fma(float(bu1.scale), du1, u1);
    u2 = fma(float(bu2.scale), du2, u2);
    u3 = fma(float(bu3.scale), du3, u3);
  }}
  float4 gs = float4(
      ucl::SubGroupReduceAdd(g0), ucl::SubGroupReduceAdd(g1),
      ucl::SubGroupReduceAdd(g2), ucl::SubGroupReduceAdd(g3));
  float4 us = float4(
      ucl::SubGroupReduceAdd(u0), ucl::SubGroupReduceAdd(u1),
      ucl::SubGroupReduceAdd(u2), ucl::SubGroupReduceAdd(u3));
  if (part == 0) {{ pg[sg] = gs; pu[sg] = us; }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 gsum = float4(0.0f), usum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) {{ gsum += pg[s]; usum += pu[s]; }}
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gsum[lane];
      float up = usum[lane];
      {swiglu}
      if (base_col + lane >= {columns}) result[lane] = 0.0f;
    }}
    args.output.Write(result, row, 0, slice);
  }}
"#
    )
}
