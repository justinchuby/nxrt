use super::*;

pub(super) fn metal_half_gemm_m4_direct(
    dtype: DataType,
    mixed: bool,
    rows: usize,
    columns: usize,
    depth: usize,
    tile_m: usize,
    tile_n: usize,
) -> String {
    let elem = if dtype == DataType::BFloat16 {
        "bfloat"
    } else {
        "half"
    };
    let input = if mixed { "float" } else { elem };
    let slab_floats = tile_m * tile_n;
    let m_halves = tile_m / 32;
    let slices_per_vec = tile_n / 16;
    let tail_mask = if columns.is_multiple_of(4) {
        ""
    } else {
        r#"
          int base_c = s * 4;
          if (base_c + 3 >= {columns}) {
            if (base_c + 1 >= {columns}) out_v.y = 0.0f;
            if (base_c + 2 >= {columns}) out_v.z = 0.0f;
            if (base_c + 3 >= {columns}) out_v.w = 0.0f;
          }"#
    }
    .replace("{columns}", &columns.to_string());
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[{slab_floats}];
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * {tile_m};
  int col0 = ucl::GetGroupId<2>() * {tile_n};
  int m_rem = min({tile_m}, {rows} - row0);
  int n_rem = min({tile_n}, {columns} - col0);
  device {input}* x_ptr =
      reinterpret_cast<device {input}*>(args.x.GetHandle()) + ulong(row0) * {depth};
  device {elem}* w_ptr =
      reinterpret_cast<device {elem}*>(args.weights.GetHandle()) + ulong(col0) * {depth};
  auto tA = tensor<device {input}, dextents<int32_t, 2>, tensor_inline>(
      x_ptr, dextents<int32_t, 2>({depth}, m_rem));
  auto tB = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      w_ptr, dextents<int32_t, 2>({depth}, n_rem));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile_m}, {tile_n}, mpp::tensor_ops::dynamic_length_v<int>, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  mm.run(tA, tB, c0);
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      slab, dextents<int32_t, 2>({tile_n}, {tile_m}));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  int a_row = local >> 2;
  int a_vec = local & 3;
  int slice0 = col0 >> 2;
  for (int hm = 0; hm < {m_halves}; ++hm) {{
    int r_local = a_row + hm * 32;
    int r_in = row0 + r_local;
    if (r_in < {rows}) {{
      for (int p = 0; p < {slices_per_vec}; ++p) {{
        int s = slice0 + a_vec * {slices_per_vec} + p;
        if (s < args.output.Slices()) {{
          int off = r_local * {tile_n} + (a_vec * {slices_per_vec} + p) * 4;
          float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);{tail_mask}
          args.output.Write(out_v, r_in, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

pub(super) fn metal_half_gemm_m4_direct_splitk(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
    tile_m: usize,
    row_tiles: usize,
    k_chunk: usize,
) -> String {
    let elem = if dtype == DataType::BFloat16 {
        "bfloat"
    } else {
        "half"
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int gy = ucl::GetGroupId<1>();
  int sk = gy / {row_tiles};
  int row0 = (gy % {row_tiles}) * {tile_m};
  int col0 = ucl::GetGroupId<2>() * 32;
  int m_rem = min({tile_m}, {rows} - row0);
  int n_rem = min(32, {columns} - col0);
  ulong k0 = ulong(sk) * {k_chunk};
  device {elem}* x_ptr =
      reinterpret_cast<device {elem}*>(args.x.GetHandle()) + ulong(row0) * {depth} + k0;
  device {elem}* w_ptr =
      reinterpret_cast<device {elem}*>(args.weights.GetHandle()) + ulong(col0) * {depth} + k0;
  device float* out_ptr =
      reinterpret_cast<device float*>(args.output.GetHandle())
      + (ulong(sk) * {rows} + ulong(row0)) * {columns} + col0;
  auto tA_full = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x_ptr, dextents<int32_t, 2>({depth}, m_rem));
  auto tB_full = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      w_ptr, dextents<int32_t, 2>({depth}, n_rem));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      out_ptr, dextents<int32_t, 2>({columns}, m_rem));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile_m}, 32, 1024, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<
      decltype(tA_full.slice<1024, {tile_m}>(0, 0)),
      decltype(tB_full.slice<1024, 32>(0, 0)),
      float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  for (int kk = 0; kk < {k_chunk}; kk += 1024) {{
    auto sA = tA_full.slice<1024, {tile_m}>(kk, 0);
    auto sB = tB_full.slice<1024, 32>(kk, 0);
    mm.run(sA, sB, c0);
  }}
  c0.store(tC);
}}
"#
    )
}

pub(super) fn metal_half_gemm_splitk_reduce(
    rows: usize,
    slices: usize,
    split_k: usize,
    wg_threads: usize,
) -> String {
    let plane_vec4 = rows * slices;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int r = ucl::GetGroupId<1>();
  int s = ucl::GetGroupId<2>() * {wg_threads} + ucl::GetLocalId<0>();
  if (r >= {rows} || s >= {slices}) return;
  device const float4* partial =
      reinterpret_cast<device const float4*>(args.partial.GetHandle());
  ulong base = ulong(r) * {slices} + s;
  float4 acc = partial[base];
  for (int k = 1; k < {split_k}; ++k) {{
    acc += partial[ulong(k) * {plane_vec4} + base];
  }}
  args.output.Write(acc, r, 0, s);
}}
"#
    )
}

pub(super) fn metal_half_gemm_m4_64x64(
    dtype: DataType,
    rows: usize,
    columns: usize,
    blocks: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let (elem, elem4, zero, conv_w0a, conv_w0b, conv_w1a, conv_w1b) = if dtype == DataType::BFloat16
    {
        (
            "bfloat",
            "bfloat4",
            "bfloat4(0.0bf)",
            "as_type<bfloat4>(ushort4(w_col0[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col0[w_idx + 1]))",
            "as_type<bfloat4>(ushort4(w_col1[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col1[w_idx + 1]))",
        )
    } else {
        (
            "half",
            "half4",
            "half4(0.0h)",
            "as_type<half4>(ushort4(w_col0[w_idx]))",
            "as_type<half4>(ushort4(w_col0[w_idx + 1]))",
            "as_type<half4>(ushort4(w_col1[w_idx]))",
            "as_type<half4>(ushort4(w_col1[w_idx + 1]))",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // 8.0 KB shared slab: As[64*32] + Bs[64*32] in {elem}; reused at epilogue as [32*64] float.
  threadgroup float slab[2048];
  threadgroup {elem}* As = reinterpret_cast<threadgroup {elem}*>(slab);
  threadgroup {elem}* Bs = As + 64 * 32;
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
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col0 = weights + c_clamped0 * {vec4};
  device const packed_ushort4* w_col1 = weights + c_clamped1 * {vec4};
  auto tA0 = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tA1 = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As + 32 * 32, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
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
    *reinterpret_cast<threadgroup {elem4}*>(As + ao0) = {elem4}((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup {elem4}*>(As + ao0 + 4) = {elem4}((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f));
    if (has_hi) {{
      *reinterpret_cast<threadgroup {elem4}*>(As + ao1) = {elem4}((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f));
      *reinterpret_cast<threadgroup {elem4}*>(As + ao1 + 4) = {elem4}((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f));
    }}
    int w_idx = block * 8 + w_lane * 2;
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo0) = c_valid0 ? {conv_w0a} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo0 + 4) = c_valid0 ? {conv_w0b} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo1) = c_valid1 ? {conv_w1a} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo1 + 4) = c_valid1 ? {conv_w1b} : {zero};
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

pub(super) fn metal_half_gemm_m4_32x32(
    dtype: DataType,
    rows: usize,
    columns: usize,
    blocks: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let (elem, elem4, zero, conv_wa, conv_wb) = if dtype == DataType::BFloat16 {
        (
            "bfloat",
            "bfloat4",
            "bfloat4(0.0bf)",
            "as_type<bfloat4>(ushort4(w_col[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col[w_idx + 1]))",
        )
    } else {
        (
            "half",
            "half4",
            "half4(0.0h)",
            "as_type<half4>(ushort4(w_col[w_idx]))",
            "as_type<half4>(ushort4(w_col[w_idx + 1]))",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // 4.0 KB shared slab: As[32*32] + Bs[32*32] in {elem}; reused at epilogue as [32*32] float.
  threadgroup float slab[1024];
  threadgroup {elem}* As = reinterpret_cast<threadgroup {elem}*>(slab);
  threadgroup {elem}* Bs = As + 32 * 32;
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
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col = weights + c_clamped * {vec4};
  auto tA = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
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
    *reinterpret_cast<threadgroup {elem4}*>(As + ao) = {elem4}((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup {elem4}*>(As + ao + 4) = {elem4}((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice + 1) : float4(0.0f));
    int w_idx = block * 8 + w_lane * 2;
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo) = c_valid ? {conv_wa} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo + 4) = c_valid ? {conv_wb} : {zero};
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

pub(super) fn metal_half_gemm_simdgroup_64x32(
    dtype: DataType,
    rows: usize,
    columns: usize,
    blocks: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let widen = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let wa = widen("ushort4(w_col[w_idx])");
    let wb = widen("ushort4(w_col[w_idx + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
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
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col = weights + c_clamped * {vec4};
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
    int w_idx = block * 8 + w_lane * 2;
    float4 va = c_valid ? {wa} : float4(0.0f);
    float4 vb = c_valid ? {wb} : float4(0.0f);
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

pub(super) fn metal_half_gemm_narrow(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
) -> String {
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let wa = widen("ushort4(w_col[idx2])");
    let wb = widen("ushort4(w_col[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int lane = local & 31;
  int sg = local >> 5;
  int row = ucl::GetGroupId<1>() * 4 + sg;
  if (row >= {rows}) return;
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  float acc[8];
  for (int c = 0; c < {columns}; ++c) acc[c] = 0.0f;
  for (int i = lane; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(row, 0, idx2);
    float4 x1 = args.x.Read(row, 0, idx2 + 1);
    for (int c = 0; c < {columns}; ++c) {{
      device const packed_ushort4* w_col = weights + c * {vec4};
      acc[c] += dot(x0, {wa}) + dot(x1, {wb});
    }}
  }}
  // The elementwise linker derives its temporary names from the Write operand.
  float out_v[8];
  for (int c = 0; c < 8; ++c) out_v[c] = 0.0f;
  for (int c = 0; c < {columns}; ++c) {{
    out_v[c] = ucl::SubGroupReduceAdd(acc[c]);
  }}
  if (lane == 0) {{
    float4 result0 = float4(out_v[0], out_v[1], out_v[2], out_v[3]);
    args.output.Write(result0, row, 0, 0);
    if ({columns} > 4) {{
      float4 result1 = float4(out_v[4], out_v[5], out_v[6], out_v[7]);
      args.output.Write(result1, row, 0, 1);
    }}
  }}
}}
"#
    )
}

/// Each split subgroup stores one float4 per row before reduction.
/// The single-subgroup variant needs no shared memory.
pub(super) fn half_row_groups(
    rows: usize,
    slices: usize,
    vec8: usize,
    bytes: u32,
    supports: impl Fn(u32) -> Result<bool>,
) -> Result<usize> {
    if slices >= 256 || vec8 < 32 {
        return Ok(1);
    }
    let capacity = bytes as usize / (16 * rows);
    for (groups, eligible) in [
        (8, slices < 128 && vec8 >= 256),
        (4, slices <= 128 && vec8 >= 128),
        (2, true),
    ] {
        if eligible && groups <= capacity && supports(groups as u32 * 32)? {
            return Ok(groups);
        }
    }
    Ok(1)
}

#[test]
fn half_row_groups_fit_partial_storage_and_threads() -> Result<()> {
    let pick = |bytes, limit| half_row_groups(3, 16, 256, bytes, |n| Ok(n <= limit));
    for groups in [2, 4, 8] {
        let bytes = 3 * 16 * groups;
        assert_eq!(pick(bytes, 256)?, groups as usize);
        assert_eq!(pick(bytes - 1, 256)?, groups as usize / 2);
        assert_eq!(pick(bytes, groups * 32 - 1)?, groups as usize / 2);
    }
    assert_eq!(pick(0, 256)?, 1);
    Ok(())
}

pub(super) fn metal_half_gemm_small_m(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
    sg_per_wg: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    if sg_per_slice == 1 {
        return format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0[{rows}]; float t1[{rows}]; float t2[{rows}]; float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{ t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f; }}
  for (int i = part; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 a0 = {w_a0}; float4 b0 = {w_b0};
    float4 a1 = {w_a1}; float4 b1 = {w_b1};
    float4 a2 = {w_a2}; float4 b2 = {w_b2};
    float4 a3 = {w_a3}; float4 b3 = {w_b3};
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, idx2);
      float4 x1 = args.x.Read(r, 0, idx2 + 1);
      t0[r] += dot(x0, a0) + dot(x1, b0);
      t1[r] += dot(x0, a1) + dot(x1, b1);
      t2[r] += dot(x0, a2) + dot(x1, b2);
      t3[r] += dot(x0, a3) + dot(x1, b3);
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float r0 = ucl::SubGroupReduceAdd(t0[r]);
    float r1 = ucl::SubGroupReduceAdd(t1[r]);
    float r2 = ucl::SubGroupReduceAdd(t2[r]);
    float r3 = ucl::SubGroupReduceAdd(t3[r]);
    if (part == 0) {{
      float4 result = float4(
          r0,
          base_col + 1 < {columns} ? r1 : 0.0f,
          base_col + 2 < {columns} ? r2 : 0.0f,
          base_col + 3 < {columns} ? r3 : 0.0f);
      args.output.Write(result, r, 0, slice);
    }}
  }}
}}
"#
        );
    }
    let stride = sg_per_slice * 32;
    let partial_count = sg_per_slice * rows;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 partials[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0[{rows}]; float t1[{rows}]; float t2[{rows}]; float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{ t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f; }}
  for (int i = local; i < {vec8}; i += {stride}) {{
    int idx2 = i * 2;
    float4 a0 = {w_a0}; float4 b0 = {w_b0};
    float4 a1 = {w_a1}; float4 b1 = {w_b1};
    float4 a2 = {w_a2}; float4 b2 = {w_b2};
    float4 a3 = {w_a3}; float4 b3 = {w_b3};
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, idx2);
      float4 x1 = args.x.Read(r, 0, idx2 + 1);
      t0[r] += dot(x0, a0) + dot(x1, b0);
      t1[r] += dot(x0, a1) + dot(x1, b1);
      t2[r] += dot(x0, a2) + dot(x1, b2);
      t3[r] += dot(x0, a3) + dot(x1, b3);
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
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}
