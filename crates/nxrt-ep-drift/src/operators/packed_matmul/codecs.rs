use super::*;

// Single-row projections have no row parallelism or cross-slice sharing.
// Schedule each four-column slice independently for the 4/5-bit affine
// formats. Keep groups of four SIMD groups for tiled projections.
pub(super) fn projection_subgroups(
    builder: &crate::drift::builder::Builder,
    format: Format,
    rows: usize,
    slices: usize,
) -> Result<usize> {
    if (matches!(format, Format::Q4_0 | Format::Q4K | Format::Q5K) && rows == 1)
        || slices < 4
        || !builder.supports_x_workgroup(128)?
    {
        Ok(1)
    } else {
        Ok(4)
    }
}

// An original Q4_0 block is one half followed by 16 packed bytes.
// Four lanes split a block. The low nibbles encode elements 0..15,
// the high nibbles encode 16..31. Reuse both activation vectors across
// four output columns. packed_ushort2 only requires half alignment.
pub(super) fn metal_q4_0_projection(
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
    swiglu: bool,
) -> String {
    // Both banks consume the same register-resident low/high activation vectors.
    let dot = |bank: &str, accumulator: &str| {
        format!(
            r#"{{
      device const Q4Block& block = {bank}[min(col+i, {columns}-1) * {blocks} + b];
      uchar4 codes = as_type<uchar4>(ushort2(block.values[lane & 3]));
      float4 low = float4(codes & uchar4(15)) - 8.0f;
      float4 high = float4(codes >> 4) - 8.0f;
      {accumulator}[i] = fma(float(block.scale), dot(low, lo) + dot(high, hi), {accumulator}[i]);
      }}"#
        )
    };
    let gate_dot = dot("weights", "acc");
    let (up_decl, up_dot, combine) = if swiglu {
        (
            r#"device const Q4Block* up = reinterpret_cast<device const Q4Block*>(args.up_weights.GetHandle());
  float4 up_acc = float4(0.0f);"#,
            dot("up", "up_acc"),
            r#"float4 other = float4(simd_sum(up_acc.x),simd_sum(up_acc.y),simd_sum(up_acc.z),simd_sum(up_acc.w));
  float4 e = exp(-abs(sum));
  float4 sig = select(e / (1.0f + e), 1.0f / (1.0f + e), sum >= 0.0f);
  sum = (sum * sig) * other;"#,
        )
    } else {
        ("", String::new(), "")
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q4Block {{ half scale; packed_ushort2 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int lane = local & 31;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + (local >> 5);
  int col = slice * 4;
  if (col >= {columns}) return;
  device const Q4Block* weights = reinterpret_cast<device const Q4Block*>(args.weights.GetHandle());
  {up_decl}
  float4 acc = float4(0.0f);
  for (int b = lane >> 2; b < {blocks}; b += 8) {{
    int offset = b * 8 + (lane & 3);
    float4 lo = args.x.Read(row, 0, offset);
    float4 hi = args.x.Read(row, 0, offset + 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
      {gate_dot}
      {up_dot}
    }}
  }}
  float4 sum = float4(simd_sum(acc.x),simd_sum(acc.y),simd_sum(acc.z),simd_sum(acc.w));
  {combine}
  if (lane == 0) {{
    if (col + 1 >= {columns}) sum.y = 0.0f;
    if (col + 2 >= {columns}) sum.z = 0.0f;
    if (col + 3 >= {columns}) sum.w = 0.0f;
    args.output.Write(sum, row, 0, slice);
  }}
}}
"#
    )
}

// Each SIMD group computes four columns and up to four activation rows.
// Minimize the number of register rows while keeping the minimum
// number of weight passes for a four-row tile. Five rows use two
// three-row tiles, so only one clamped row needs a redundant dot.
pub(super) fn projection_rows(rows: usize) -> (usize, usize) {
    let groups = rows.div_ceil(4);
    (rows.div_ceil(groups), groups)
}

// One Q1_0 block stores a half scale followed by 128 little-endian sign
// bits. Assign half a SIMD group per block. The last 16 lanes can have
// no work on odd block counts but still participate in the reduction.
fn metal_q1_0_projection(columns: usize, blocks: usize, sg_per_wg: usize) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q1Block {{ half scale; uchar signs[16]; }};
  int local = ucl::GetLocalId<0>();
  int lane = local & 31;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + (local >> 5);
  int col = slice * 4;
  if (col >= {columns}) return;
  device const Q1Block* weights = reinterpret_cast<device const Q1Block*>(args.weights.GetHandle());
  float4 acc = float4(0.0f);
  for (int b = lane >> 4; b < {blocks}; b += 2) {{
    int offset = b * 32 + (lane & 15) * 2;
    float4 lo = args.x.Read(row, 0, offset);
    float4 hi = args.x.Read(row, 0, offset + 1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
      device const Q1Block& w = weights[min(col+i, {columns}-1) * {blocks} + b];
      uint bits = uint(w.signs[lane & 15]);
      float4 d = float4(float(w.scale));
      float4 low = select(-d, d, (uint4(bits) & uint4(1,2,4,8)) != uint4(0));
      float4 high = select(-d, d, (uint4(bits) & uint4(16,32,64,128)) != uint4(0));
      acc[i] += dot(low, lo) + dot(high, hi);
    }}
  }}
  float4 sum = float4(simd_sum(acc.x),simd_sum(acc.y),simd_sum(acc.z),simd_sum(acc.w));
  if (lane == 0) {{
    if (col + 1 >= {columns}) sum.y = 0.0f;
    if (col + 2 >= {columns}) sum.z = 0.0f;
    if (col + 3 >= {columns}) sum.w = 0.0f;
    args.output.Write(sum, row, 0, slice);
  }}
}}
"#
    )
}

// A lane owns two sets of four codes in each 256-value superblock. Decode
// the same bytes once for all rows and keep every partial sum in registers.
pub(super) fn metal_k_projection(
    format: Format,
    rows: usize,
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
) -> (String, usize) {
    if format == Format::Q1_0 {
        return (metal_q1_0_projection(columns, blocks, sg_per_wg), rows);
    }
    let (tile, groups) = projection_rows(rows);
    let bytes = format.block().1;
    let scales = r#"
      float2 factors = float2(*reinterpret_cast<device const half2*>(p));
      float d = factors.x, dm = factors.y;
      // Two consecutive 32-element groups share each pair of scale bytes.
      // Extract both byte fields in parallel before widening to float.
      device const ushort* meta = reinterpret_cast<device const ushort*>(p+4) + (g & 1);
      uint s = meta[0], m = meta[2], extra = meta[4];
      uint ds = g < 2 ? s & 0x3f3fu : (extra & 0x0f0fu) | ((s & 0xc0c0u) >> 2);
      uint ms = g < 2 ? m & 0x3f3fu : ((extra >> 4) & 0x0f0fu) | ((m & 0xc0c0u) >> 2);
      uint2 scale = uint2(ds & 255u, ds >> 8);
      uint2 bias = uint2(ms & 255u, ms >> 8);
"#;
    // Four lanes share a 32-value IQ subscale. Each lane reads two
    // four-element vectors sixteen positions apart. K formats use 64-value groups.
    let width = if matches!(format, Format::Iq4Xs | Format::Iq3S) {
        4
    } else {
        8
    };
    let iq_decode;
    let (header, decode) = match format {
        Format::Q4K => (
            scales,
            r#"
      uchar4 codes = *reinterpret_cast<device const uchar4*>(p + 16 + g*32 + j);
      float4 lo = float4(codes & uchar4(15));
      float4 hi = float4(codes >> 4);
"#,
        ),
        Format::Q5K => (
            scales,
            r#"
      uchar4 codes = *reinterpret_cast<device const uchar4*>(p + 48 + g*32 + j);
      uchar4 top = *reinterpret_cast<device const uchar4*>(p + 16 + j) >> uint(g*2);
      float4 lo = float4((codes & uchar4(15)) | ((top & uchar4(1)) << 4));
      float4 hi = float4((codes >> 4) | ((top & uchar4(2)) << 3));
"#,
        ),
        Format::Q6K => (
            "",
            r#"
      float d = float(*reinterpret_cast<device const half*>(p+208));
      int sc = 192 + g*4 + (j >> 4);
      float2 scale = float2(as_type<char>(p[sc]), as_type<char>(p[sc+2]));
      // 210-byte blocks only guarantee two-byte alignment.
      device const uchar* l = p + (g >> 1)*64 + j;
      device const uchar* h = p + 128 + (g >> 1)*32 + j;
      uint shift = uint((g & 1)*4);
      uchar4 a = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(l)));
      uchar4 b = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(l+32)));
      uchar4 top = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(h))) >> shift;
      float4 lo = float4(((a >> shift) & uchar4(15)) | ((top & uchar4(3)) << 4)) - 32.0f;
      float4 hi = float4(((b >> shift) & uchar4(15)) | ((top & uchar4(12)) << 2)) - 32.0f;
"#,
        ),
        Format::Iq4Xs => {
            iq_decode = format!(
                r#"
      const char digits[16] = {{ {} }};
      float d = float(*reinterpret_cast<device const half*>(p));
      int low = (p[4+g/2] >> (4*(g%2))) & 15;
      int high = (p[2+g/4] >> (2*(g%4))) & 3;
      float delta = d * float((low | (high << 4)) - 32);
      uchar4 codes = *reinterpret_cast<device const uchar4*>(p+8+16*g+j);
      float4 lo, hi;
      #pragma unroll
      for (int t=0;t<4;++t) {{
        lo[t] = delta * float(digits[codes[t] & 15]);
        hi[t] = delta * float(digits[codes[t] >> 4]);
      }}
"#,
                nxrt_quantization::IQ4_NL_CODEBOOK
                    .iter()
                    .map(i8::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            ("", iq_decode.as_str())
        }
        Format::Iq3S => {
            iq_decode = format!(
                r#"
      float d = float(*reinterpret_cast<device const half*>(p));
      float delta = d * float(1 + 2*((p[106+g/2] >> (4*(g%2))) & 15));
      float4 values[2];
      #pragma unroll
      for (int t=0;t<2;++t) {{
        int v = j/4 + 4*t;
        int word = {grid} + int(p[2+8*g+v]) + (((p[66+g] >> v) & 1) << 8);
        uchar4 mag = as_type<uchar4>(args.iq_table.Read(0,0,word/4)[word%4]);
        uint signs = uint(p[74+4*g+v/2]) >> (4*(v%2));
        values[t] = select(float4(mag), -float4(mag), (uint4(signs) & uint4(1,2,4,8)) != 0u) * delta;
      }}
      float4 lo = values[0], hi = values[1];
"#,
                grid = packed_codecs::iq::IQ3S
            );
            ("", iq_decode.as_str())
        }
        _ => unreachable!("unsupported tiled projection bank"),
    };
    let dot = if matches!(format, Format::Q4K | Format::Q5K) {
        r#"float4 a = xl[r], b = xh[r];
        float dl = lo.x*a.x + lo.y*a.y + lo.z*a.z + lo.w*a.w;
        float dh = hi.x*b.x + hi.y*b.y + hi.z*b.z + hi.w*b.w;
        float sl = a.x+a.y+a.z+a.w, sh = b.x+b.y+b.z+b.w;
        acc[r][c] += d * (float(scale.x)*dl + float(scale.y)*dh)
                   - dm * (float(bias.x)*sl + float(bias.y)*sh);"#
    } else if width == 4 {
        "acc[r][c] += dot(lo, xl[r]) + dot(hi, xh[r]);"
    } else {
        "acc[r][c] += d * (scale.x*dot(lo, xl[r]) + scale.y*dot(hi, xh[r]));"
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int lane = tid & 31;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + (tid >> 5);
  int col = slice * 4;
  if (col >= {columns}) return;
  int row = ucl::GetGroupId<1>() * {tile};
  int g = lane / {width};
  int j = (lane % {width}) * 4;
  device const uchar* bank = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  float4 acc[{tile}];
  #pragma unroll
  for (int r=0; r<{tile}; ++r) acc[r] = float4(0.0f);
  for (int blk=0; blk<{blocks}; ++blk) {{
    int x = blk * 64 + g * (2*{width}) + (lane % {width});
    float4 xl[{tile}], xh[{tile}];
    #pragma unroll
    for (int r=0; r<{tile}; ++r) {{
      int src = min(row+r, {rows}-1);
      xl[r] = args.x.Read(src, 0, x);
      xh[r] = args.x.Read(src, 0, x+{width});
    }}
    #pragma unroll
    for (int c=0; c<4; ++c) {{
      device const uchar* p = bank + (min(col+c, {columns}-1)*{blocks} + blk)*{bytes};
      {header}
      {decode}
      #pragma unroll
      for (int r=0; r<{tile}; ++r) {{
        {dot}
      }}
    }}
  }}
  #pragma unroll
  for (int r=0; r<{tile}; ++r) {{
    float4 v = float4(simd_sum(acc[r].x), simd_sum(acc[r].y), simd_sum(acc[r].z), simd_sum(acc[r].w));
    if (lane == 0 && row+r < {rows}) {{
      if (col+1 >= {columns}) v.y = 0.0f;
      if (col+2 >= {columns}) v.z = 0.0f;
      if (col+3 >= {columns}) v.w = 0.0f;
      args.output.Write(v, row+r, 0, slice);
    }}
  }}
}}
"#
    );
    (source, groups)
}

pub(super) fn codec_dot(format: Format, row_bytes: usize) -> String {
    let (block, block_bytes) = format.block();
    let decode = packed_codecs::decode_program(format as i32)
        .replace("args.src", "args.weights")
        .replace("result[lane]", "decoded");
    format!(
        r#"
    for (int block = first_block; block < last_block; block += step) {{
      int base = column * {row_bytes} + block * {block_bytes};
      for (int i = 0; i < {block}; ++i) {{
        float decoded = 0.0f;
        {decode}
        int k = block * {block} + i;
        total += decoded * args.x.Read(row, 0, k / 4)[k % 4];
      }}
    }}
"#
    )
}

pub(in super::super) fn shader(
    columns: usize,
    blocks: usize,
    block_bytes: usize,
    row_bytes: usize,
    partials: usize,
    subgroup: bool,
) -> String {
    let dot = q8_bank(block_bytes, row_bytes, 0, "column");
    projection_shader(columns, blocks, partials, subgroup, &dot)
}

pub(in super::super) fn projection_shader(
    columns: usize,
    blocks: usize,
    partials: usize,
    subgroup: bool,
    dot: &str,
) -> String {
    let blocks_per_partial = blocks.div_ceil(partials);
    let (row, part, range, step, reduce, write) = if subgroup {
        (
            "ucl::GetGlobalId<1>()",
            "ucl::GetGlobalId<0>()",
            format!("int first_block = part; int last_block = {blocks};"),
            32,
            "ucl::SubGroupReduceAdd(total)",
            "if (part == 0) args.output.Write(result, row, 0, slice);",
        )
    } else {
        (
            "ucl::GetGlobalId<0>()",
            "ucl::GetGlobalId<1>()",
            format!(
                "int first_block = part * {blocks_per_partial}; int last_block = min(first_block + {blocks_per_partial}, {blocks});"
            ),
            1,
            "total",
            "args.output.Write(result, row, part, slice);",
        )
    };
    let check = if subgroup {
        ""
    } else {
        "part >= args.output.Height() ||"
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = {row};
  int part = {part};
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || {check}
      slice >= args.output.Slices()) return;
  {range}
  const int step = {step};
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float total = 0.0f;
    {dot}
    result[lane] = {reduce};
  }}
  {write}
}}
"#
    )
}

pub(super) fn ordered_row_projection(columns: usize, blocks: usize, dot: &str) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int column = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int local = ucl::GetLocalId<0>();
  int leader = (local / 4) * 4;
  int first_block = 0;
  int last_block = {blocks};
  const int step = 1;
  float total = 0.0f;
  if (column < {columns}) {{
    {dot}
  }}
  float4 result;
  result.x = total;
  result.y = ucl::SubGroupShuffleDown(total, 1u);
  result.z = ucl::SubGroupShuffleDown(total, 2u);
  result.w = ucl::SubGroupShuffleDown(total, 3u);
  if (local == leader && column < {columns}) args.output.Write(result, row, 0, column / 4);
}}
"#
    )
}

pub(super) struct Q8PrefillTile {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) shader: fn(usize, usize, usize) -> String,
    pub(super) accepts: fn(usize, usize, bool) -> bool,
}

pub(super) fn q8_prefill_tile(
    rows: usize,
    columns: usize,
    tensor_ops: bool,
) -> Option<&'static Q8PrefillTile> {
    const TILES: &[Q8PrefillTile] = &[
        Q8PrefillTile {
            m: 32,
            n: 32,
            shader: metal_q8_gemm_m4_32x32,
            accepts: |m, n, tensor| tensor && m.div_ceil(64).saturating_mul(n.div_ceil(64)) < 256,
        },
        Q8PrefillTile {
            m: 64,
            n: 64,
            shader: metal_q8_gemm_m4_64x64,
            accepts: |_, _, tensor| tensor,
        },
        Q8PrefillTile {
            m: 64,
            n: 32,
            shader: metal_q8_gemm_simdgroup_64x32,
            accepts: |m, _, _| m >= 96,
        },
    ];
    nxrt_ep_api::registry::select_kernel(TILES, |tile| (tile.accepts)(rows, columns, tensor_ops))
        .map(|choice| choice.implementation)
}

#[test]
fn q8_prefill_tiles_preserve_fp32_across_device_tiers() {
    assert!(q8_prefill_tile(95, 964, false).is_none());
    for (rows, tensor, shape) in [
        (96, false, (64, 32)),
        (960, true, (32, 32)),
        (961, true, (64, 64)),
    ] {
        let tile = q8_prefill_tile(rows, 964, tensor).unwrap();
        assert_eq!((tile.m, tile.n), shape);
        let source = (tile.shader)(rows, 964, 4);
        assert!(source.contains("half scale;"));
        assert!(!source.contains("threadgroup half"));
        assert!(!source.contains("half4("));
    }
}
