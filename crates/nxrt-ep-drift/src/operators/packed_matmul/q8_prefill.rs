#[cfg(test)]
use super::*;

pub(super) fn metal_q8_gemm_simdgroup_64x32(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float As[64][36];
  threadgroup float Bs[32][36];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col = weights + c_clamped * {blocks};
  simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
  simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    float4 x0a = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f);
    float4 x0b = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f);
    As[a_row][ak + 0] = x0a.x; As[a_row][ak + 1] = x0a.y;
    As[a_row][ak + 2] = x0a.z; As[a_row][ak + 3] = x0a.w;
    As[a_row][ak + 4] = x0b.x; As[a_row][ak + 5] = x0b.y;
    As[a_row][ak + 6] = x0b.z; As[a_row][ak + 7] = x0b.w;
    float4 x1a = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f);
    float4 x1b = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f);
    As[a_row + 32][ak + 0] = x1a.x; As[a_row + 32][ak + 1] = x1a.y;
    As[a_row + 32][ak + 2] = x1a.z; As[a_row + 32][ak + 3] = x1a.w;
    As[a_row + 32][ak + 4] = x1b.x; As[a_row + 32][ak + 5] = x1b.y;
    As[a_row + 32][ak + 6] = x1b.z; As[a_row + 32][ak + 7] = x1b.w;
    device const Q8Block& blk = w_col[block];
    float sc = c_valid ? float(blk.scale) : 0.0f;
    ushort4 u = ushort4(blk.values[w_lane]);
    float4 va = float4(as_type<char4>(u.xy)) * sc;
    float4 vb = float4(as_type<char4>(u.zw)) * sc;
    Bs[kb + 0][b_col] = va.x; Bs[kb + 1][b_col] = va.y;
    Bs[kb + 2][b_col] = va.z; Bs[kb + 3][b_col] = va.w;
    Bs[kb + 4][b_col] = vb.x; Bs[kb + 5][b_col] = vb.y;
    Bs[kb + 6][b_col] = vb.z; Bs[kb + 7][b_col] = vb.w;
    ucl::SyncThreads<WorkGroup, Local>();
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {{
      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
      simdgroup_load(a0, &As[sg * 16 + 0][kk], 36);
      simdgroup_load(a1, &As[sg * 16 + 8][kk], 36);
      simdgroup_load(b0, &Bs[kk][0], 36);
      simdgroup_load(b1, &Bs[kk][8], 36);
      simdgroup_load(b2, &Bs[kk][16], 36);
      simdgroup_load(b3, &Bs[kk][24], 36);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c02, a0, b2, c02);
      simdgroup_multiply_accumulate(c03, a0, b3, c03);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
      simdgroup_multiply_accumulate(c12, a1, b2, c12);
      simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  simdgroup_store(c00, &As[sg * 16 + 0][0], 36);
  simdgroup_store(c01, &As[sg * 16 + 0][8], 36);
  simdgroup_store(c02, &As[sg * 16 + 0][16], 36);
  simdgroup_store(c03, &As[sg * 16 + 0][24], 36);
  simdgroup_store(c10, &As[sg * 16 + 8][0], 36);
  simdgroup_store(c11, &As[sg * 16 + 8][8], 36);
  simdgroup_store(c12, &As[sg * 16 + 8][16], 36);
  simdgroup_store(c13, &As[sg * 16 + 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();
  int slice0 = col0 >> 2;
  int s0 = slice0 + a_vec * 2;
  int s1 = s0 + 1;
  int c0 = a_vec * 8;
  if (r_in0 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row][c0], As[a_row][c0 + 1], As[a_row][c0 + 2], As[a_row][c0 + 3]);
      args.output.Write(out0, r_in0, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row][c0 + 4], As[a_row][c0 + 5], As[a_row][c0 + 6], As[a_row][c0 + 7]);
      args.output.Write(out1, r_in0, 0, s1);
    }}
  }}
  if (r_in1 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row + 32][c0], As[a_row + 32][c0 + 1], As[a_row + 32][c0 + 2], As[a_row + 32][c0 + 3]);
      args.output.Write(out0, r_in1, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row + 32][c0 + 4], As[a_row + 32][c0 + 5], As[a_row + 32][c0 + 6], As[a_row + 32][c0 + 7]);
      args.output.Write(out1, r_in1, 0, s1);
    }}
  }}
}}
"#
    )
}

pub(super) fn q8_gate(enabled: bool, row: &str) -> impl std::fmt::Display + '_ {
    std::fmt::from_fn(move |f| {
        if enabled {
            write!(f, "result *= args.gate.Read({row}, 0, 0).x;")
        } else {
            Ok(())
        }
    })
}

#[test]
fn packed_projection_balances_rows_without_extra_weight_reads() {
    for (rows, tile, groups) in [
        (1, 1, 1),
        (4, 4, 1),
        (5, 3, 2),
        (6, 3, 2),
        (7, 4, 2),
        (8, 4, 2),
        (9, 3, 3),
        (10, 4, 3),
        (16, 4, 4),
        (33, 4, 9),
    ] {
        assert_eq!(projection_rows(rows), (tile, groups));
        let (source, actual) = metal_k_projection(Format::Q4K, rows, 13, 2, 1);
        assert_eq!(actual, groups);
        assert!(source.contains(&format!("float4 acc[{tile}]")));
    }
}

#[test]
fn q8_projection_clamps_partial_columns_and_gates_once() {
    for gate in [false, true] {
        for (source, row) in [
            (metal_q8_gemm_prefill(5, 7, 17, 4, 2, gate, None, None), "r"),
            (metal_q8_gemm_prefill_split(5, 7, 17, 4, gate, None), "r"),
            (metal_q8_4col(7, 17, 2, "READ_PAIR", gate), "row"),
            (metal_q8_4col_split(7, 17, 4, "READ_PAIR", gate), "row"),
        ] {
            assert!(source.contains("min(base_col + 3, 6)"));
            assert!(source.contains("weights + c3 * 17"));
            assert_eq!(source.matches("args.gate.Read").count(), usize::from(gate));
            if gate {
                assert!(source.contains(&format!("args.gate.Read({row}, 0, 0)")));
            }
        }
    }
}

// Resolve both vectors separately. For a head with an odd number of
// float4 slices the second vector can belong to the next logical head.
fn q8_activation_reads(head_view: Option<[i32; 3]>) -> [String; 2] {
    ["x_idx", "x_idx + 1"].map(|s| {
        if let Some([groups, channels, width]) = head_view {
            let slices = width / 4;
            format!("args.x.Read(((({s}) / {slices}) % {groups}) * {channels} + (({s}) / {slices}) / {groups}, r, ({s}) % {slices})")
        } else {
            format!("args.x.Read(r, 0, {s})")
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn metal_q8_gemm_prefill(
    rows: usize,
    columns: usize,
    blocks: usize,
    tile_m: usize,
    sg_per_wg: usize,
    has_gate: bool,
    partition: Option<usize>,
    head_view: Option<[i32; 3]>,
) -> String {
    let [xa, xb] = q8_activation_reads(head_view);
    let (limit, write) = match partition {
        None => (
            "args.output.Slices()".to_owned(),
            "args.output.Write(result, r, 0, slice);".to_owned(),
        ),
        Some(cut) => (
            columns.div_ceil(4).to_string(),
            format!(
                "if (slice < {cut}) args.left.Write(result, r, 0, slice); else args.right.Write(result, r, 0, slice - {cut});"
            ),
        ),
    };
    let last_col = columns - 1;
    let last_row = rows - 1;
    let gate_epilogue = q8_gate(has_gate, "r");
    shader_template!(
        xa, xb, tile_m, sg_per_wg, rows, last_col, blocks, last_row, columns, gate_epilogue, limit, write;
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int row0 = ucl::GetGlobalId<1>() * {tile_m};
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row0 >= {rows} || slice >= {limit}) return;
"#,
        q8_weight_rows!(),
        r#"
  float t0[{tile_m}];
  float t1[{tile_m}];
  float t2[{tile_m}];
  float t3[{tile_m}];
  for (int m = 0; m < {tile_m}; ++m) {{
    t0[m] = 0.0f; t1[m] = 0.0f; t2[m] = 0.0f; t3[m] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int x_idx = block * 8 + w_lane * 2;
    {{
      device const Q8Block& b0 = w0[block]; ushort4 u0 = ushort4(b0.values[w_lane]);
      float s0 = float(b0.scale);
      float4 va = float4(as_type<char4>(u0.xy)) * s0;
      float4 vb = float4(as_type<char4>(u0.zw)) * s0;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t0[m] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b1 = w1[block]; ushort4 u1 = ushort4(b1.values[w_lane]);
      float s1 = float(b1.scale);
      float4 va = float4(as_type<char4>(u1.xy)) * s1;
      float4 vb = float4(as_type<char4>(u1.zw)) * s1;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t1[m] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b2 = w2[block]; ushort4 u2 = ushort4(b2.values[w_lane]);
      float s2 = float(b2.scale);
      float4 va = float4(as_type<char4>(u2.xy)) * s2;
      float4 vb = float4(as_type<char4>(u2.zw)) * s2;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t2[m] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b3 = w3[block]; ushort4 u3 = ushort4(b3.values[w_lane]);
      float s3 = float(b3.scale);
      float4 va = float4(as_type<char4>(u3.xy)) * s3;
      float4 vb = float4(as_type<char4>(u3.zw)) * s3;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t3[m] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
  }}
  for (int m = 0; m < {tile_m}; ++m) {{
    float r0 = ucl::SubGroupReduceAdd(t0[m]);
    float r1 = ucl::SubGroupReduceAdd(t1[m]);
    float r2 = ucl::SubGroupReduceAdd(t2[m]);
    float r3 = ucl::SubGroupReduceAdd(t3[m]);
    int r = row0 + m;
    if (part == 0 && r < {rows}) {{
      float4 result = float4(
          r0,
          base_col + 1 < {columns} ? r1 : 0.0f,
          base_col + 2 < {columns} ? r2 : 0.0f,
          base_col + 3 < {columns} ? r3 : 0.0f);
      {gate_epilogue}
      {write}
    }}
  }}
}}
"#
    )
}

pub(super) fn metal_q8_gemm_prefill_split(
    rows: usize,
    columns: usize,
    blocks: usize,
    sg_per_slice: usize,
    has_gate: bool,
    head_view: Option<[i32; 3]>,
) -> String {
    let [xa, xb] = q8_activation_reads(head_view);
    let last_col = columns - 1;
    let block_stride = sg_per_slice * 8;
    let partial_count = sg_per_slice * rows;
    let gate_epilogue = q8_gate(has_gate, "r");
    shader_template!(
        xa, xb, partial_count, last_col, blocks, rows, block_stride, sg_per_slice, columns,
        gate_epilogue;
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 partials[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
"#,
        q8_weight_rows!(),
        r#"
  float t0[{rows}];
  float t1[{rows}];
  float t2[{rows}];
  float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
    int x_idx = block * 8 + w_lane * 2;
    {{
      device const Q8Block& b0 = w0[block]; ushort4 u0 = ushort4(b0.values[w_lane]);
      float s0 = float(b0.scale);
      float4 va = float4(as_type<char4>(u0.xy)) * s0;
      float4 vb = float4(as_type<char4>(u0.zw)) * s0;
      for (int r = 0; r < {rows}; ++r) {{
        t0[r] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b1 = w1[block]; ushort4 u1 = ushort4(b1.values[w_lane]);
      float s1 = float(b1.scale);
      float4 va = float4(as_type<char4>(u1.xy)) * s1;
      float4 vb = float4(as_type<char4>(u1.zw)) * s1;
      for (int r = 0; r < {rows}; ++r) {{
        t1[r] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b2 = w2[block]; ushort4 u2 = ushort4(b2.values[w_lane]);
      float s2 = float(b2.scale);
      float4 va = float4(as_type<char4>(u2.xy)) * s2;
      float4 vb = float4(as_type<char4>(u2.zw)) * s2;
      for (int r = 0; r < {rows}; ++r) {{
        t2[r] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
    {{
      device const Q8Block& b3 = w3[block]; ushort4 u3 = ushort4(b3.values[w_lane]);
      float s3 = float(b3.scale);
      float4 va = float4(as_type<char4>(u3.xy)) * s3;
      float4 vb = float4(as_type<char4>(u3.zw)) * s3;
      for (int r = 0; r < {rows}; ++r) {{
        t3[r] += dot({xa}, va) + dot({xb}, vb);
      }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float r0 = ucl::SubGroupReduceAdd(t0[r]);
    float r1 = ucl::SubGroupReduceAdd(t1[r]);
    float r2 = ucl::SubGroupReduceAdd(t2[r]);
    float r3 = ucl::SubGroupReduceAdd(t3[r]);
    if (part == 0) partials[r * {sg_per_slice} + sg] = float4(r0, r1, r2, r3);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {rows}) {{
    int r = local;
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[r * {sg_per_slice} + s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    {gate_epilogue}
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn metal_q8_4col(
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
    read_x_pair: &str,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let gate_epilogue = q8_gate(has_gate, "row");
    shader_template!(
        sg_per_wg, last_col, blocks, read_x_pair, columns, gate_epilogue;
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
"#,
        q8_weight_rows!(),
        r#"
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += 8) {{
"#,
        q8_four_dots!(),
        r#"
  if (part == 0) {{
    float4 result = float4(
        r0,
        base_col + 1 < {columns} ? r1 : 0.0f,
        base_col + 2 < {columns} ? r2 : 0.0f,
        base_col + 3 < {columns} ? r3 : 0.0f);
    {gate_epilogue}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn metal_q8_4col_split(
    columns: usize,
    blocks: usize,
    sg_per_slice: usize,
    read_x_pair: &str,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let block_stride = sg_per_slice * 8;
    let gate_epilogue = q8_gate(has_gate, "row");
    shader_template!(
        sg_per_slice, last_col, blocks, block_stride, read_x_pair, columns, gate_epilogue;
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
"#,
        q8_weight_rows!(),
        r#"
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
"#,
        q8_four_dots!(),
        r#"
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    {gate_epilogue}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(super) fn metal_q8_gemm_m4_64x64(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  // Only the stored scale is half. Stage both operands in FP32 and
  // reuse the operand slab for the output after the last reduction.
  threadgroup float slab[4096];
  threadgroup float* As = slab;
  threadgroup float* Bs = As + 64 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 64;
  bool has_hi = (row0 + 32) < {rows};
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {columns};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col0 = weights + c_clamped0 * {blocks};
  device const Q8Block* w_col1 = weights + c_clamped1 * {blocks};
  auto tA0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tA1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(As + 32 * 32, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
  auto c1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) {{ c0[i] = 0.0f; c1[i] = 0.0f; }}
  }}
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  int ao0 = a_row * 32 + ak;
  int ao1 = (a_row + 32) * 32 + ak;
  int bo0 = b_col0 * 32 + kb;
  int bo1 = b_col1 * 32 + kb;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup float4*>(As + ao0) = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(As + ao0 + 4) = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f);
    if (has_hi) {{
      *reinterpret_cast<threadgroup float4*>(As + ao1) = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f);
      *reinterpret_cast<threadgroup float4*>(As + ao1 + 4) = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f);
    }}
    device const Q8Block& blk0 = w_col0[block];
    float sc0 = c_valid0 ? float(blk0.scale) : 0.0f;
    ushort4 u0 = ushort4(blk0.values[w_lane]);
    *reinterpret_cast<threadgroup float4*>(Bs + bo0) = float4(as_type<char4>(u0.xy)) * sc0;
    *reinterpret_cast<threadgroup float4*>(Bs + bo0 + 4) = float4(as_type<char4>(u0.zw)) * sc0;
    device const Q8Block& blk1 = w_col1[block];
    float sc1 = c_valid1 ? float(blk1.scale) : 0.0f;
    ushort4 u1 = ushort4(blk1.values[w_lane]);
    *reinterpret_cast<threadgroup float4*>(Bs + bo1) = float4(as_type<char4>(u1.xy)) * sc1;
    *reinterpret_cast<threadgroup float4*>(Bs + bo1 + 4) = float4(as_type<char4>(u1.zw)) * sc1;
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA0, tB, c0);
    if (has_hi) mm.run(tA1, tB, c1);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(64, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in0 < {rows}) {{
    for (int p = 0; p < 4; ++p) {{
      int s = slice0 + a_vec * 4 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 64 + (a_vec * 4 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in0, 0, s);
      }}
    }}
  }}
  if (has_hi) {{
    ucl::SyncThreads<WorkGroup, Local>();
    c1.store(tC);
    ucl::SyncThreads<WorkGroup, Local>();
    if (r_in1 < {rows}) {{
      for (int p = 0; p < 4; ++p) {{
        int s = slice0 + a_vec * 4 + p;
        if (s < args.output.Slices()) {{
          int off = a_row * 64 + (a_vec * 4 + p) * 4;
          float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
          args.output.Write(out_v, r_in1, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

// The reshape uses the height axis for rows and signed element offsets.
pub(super) fn mixed_projection_fits(rows: usize, columns: usize, depth: usize) -> bool {
    (128..=65535).contains(&rows)
        && columns >= 128
        && rows
            .checked_mul(depth)
            .is_some_and(|n| i32::try_from(n).is_ok())
}

#[test]
fn mixed_projection_preserves_activation_width_and_limits() {
    assert!(mixed_projection_fits(128, 128, 32));
    assert!(!mixed_projection_fits(127, 128, 32));
    assert!(!mixed_projection_fits(128, 127, 32));
    assert!(!mixed_projection_fits(65536, 128, 32));
    assert!(!mixed_projection_fits(65535, 128, 65536));
    for (dtype, element) in [(DataType::Float16, "half"), (DataType::BFloat16, "bfloat")] {
        for mixed in [false, true] {
            let source = metal_half_gemm_m4_direct(dtype, mixed, 137, 131, 128, 64, 64);
            let input = if mixed { "float" } else { element };
            assert!(source.contains(&format!("device {input}* x_ptr")));
            assert!(source.contains(&format!("device {element}* w_ptr")));
        }
    }
}

pub(super) fn metal_q8_gemm_m4_32x32(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  // Only the stored scale is half. Stage both operands in FP32 and
  // reuse the operand slab for the output after the last reduction.
  threadgroup float slab[2048];
  threadgroup float* As = slab;
  threadgroup float* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 32;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in = row0 + a_row;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col = weights + c_clamped * {blocks};
  auto tA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  int ao = a_row * 32 + a_vec * 8;
  int bo = b_col * 32 + w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup float4*>(As + ao) = (r_in < {rows}) ? args.x.Read(r_in, 0, k_slice) : float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(As + ao + 4) = (r_in < {rows}) ? args.x.Read(r_in, 0, k_slice + 1) : float4(0.0f);
    device const Q8Block& blk = w_col[block];
    float sc = c_valid ? float(blk.scale) : 0.0f;
    ushort4 u0 = ushort4(blk.values[w_lane]);
    *reinterpret_cast<threadgroup float4*>(Bs + bo) = float4(as_type<char4>(u0.xy)) * sc;
    *reinterpret_cast<threadgroup float4*>(Bs + bo + 4) = float4(as_type<char4>(u0.zw)) * sc;
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA, tB, c0);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in < {rows}) {{
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + a_vec * 2 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 32 + (a_vec * 2 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
    )
}
