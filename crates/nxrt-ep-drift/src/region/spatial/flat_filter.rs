use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn flat_filter_program(
    supports_subgroup: bool,
    supports_tensor_ops: bool,
    sharing: bool,
    batch: i32,
    ic: i32,
    bias_dtype: Option<nxrt_ir::DataType>,
    weight_dtype: nxrt_ir::DataType,
    half_prefix: bool,
    input: ConvInput,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    oc: i32,
) -> Option<Conv3dProgram> {
    use nxrt_ir::DataType;
    let packed_input = matches!(input, ConvInput::Packed | ConvInput::PackedDoubled);
    let doubled = matches!(input, ConvInput::Doubled | ConvInput::PackedDoubled);
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [dd, dh, dw] = dilations;
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];
    let kd_kh = kd * kh;
    let widen = |expr: &str, dtype: DataType| -> String {
        match dtype {
            DataType::Float32 => expr.to_string(),
            DataType::BFloat16 => format!("as_type<float>(uint({expr}) << 16u)"),
            DataType::Float16 => format!("float(as_type<half>({expr}))"),
            _ => unreachable!("validated half dtype"),
        }
    };
    let filter = if half_prefix {
        "(reinterpret_cast<device ushort*>(args.weights.GetHandle()) + 1)"
    } else {
        "args.weights.GetHandle()"
    };
    let w_load_fx = widen("w_ptr[w_base + fx]", weight_dtype);
    let bias_epilogue = match bias_dtype {
        Some(DataType::Float32) => "args.bias.Read(0, out_oc, 0, 0).x".to_string(),
        Some(dt @ (DataType::BFloat16 | DataType::Float16)) => widen(
            "reinterpret_cast<device const ushort*>(args.bias.GetHandle())[out_oc]",
            dt,
        ),
        _ => "0.0f".to_string(),
    };

    // Keep horizontally padded Conv2d/3d (e.g. VAE upsample layers with
    // `pads=[1,1,1,1]`) on the tiled `simdgroup` MMA fast path whenever `sw==1`,
    // `dw==1`, and `kw <= 12` (fits `InRow[32][44]`). Falling back to the
    // 6-nested-loop scalar shader for padded layers caused >1.3 s single-dispatch
    // Metal GPU lockups that froze macOS WindowServer for ~84 frames at a time.
    // The `i32::MAX - 32` / `i32::MAX - 31` bounds prevent signed 32-bit overflow
    // in `(ow + 31) / 32` and the shader's `s_first` floor-division on extreme pads.
    let last_h_tap = (ow as i64 - 1)
        .checked_mul(sw as i64)
        .and_then(|a| a.checked_add((kw as i64 - 1).checked_mul(dw as i64)?))
        .and_then(|a| a.checked_sub(pl as i64));
    let no_horizontal_pad = pl == 0 && last_h_tap.is_some_and(|t| t >= 0 && t < iw as i64);
    // The two stride planes also support FP32 activations. Amortize
    // staging over at least one complete eight-channel MMA fragment.
    let can_use_subgroup_tile = supports_subgroup
        && (sw == 1
            || ((packed_input || ic >= 8) && sw == 2 && kw <= 3 && ow <= (i32::MAX - 96) / 2))
        && dw == 1
        && (1..=12).contains(&kw)
        && (0..=i32::MAX - 32).contains(&pl)
        && ow <= i32::MAX - 31;
    // Only the tensor kernel consumes dense FP32 words. Other FP32
    // kernels need the standard padded filter layout.
    let float_bank = weight_dtype == DataType::Float32;
    if (float_bank || doubled) && !can_use_subgroup_tile
        || float_bank && (packed_input || half_prefix)
    {
        return None;
    }
    if !can_use_subgroup_tile {
        let bias_scalar = match bias_dtype {
            Some(DataType::Float32) => "args.bias.Read(0, c, 0, 0).x".to_string(),
            Some(dt @ (DataType::BFloat16 | DataType::Float16)) => widen(
                "reinterpret_cast<device const ushort*>(args.bias.GetHandle())[c]",
                dt,
            ),
            _ => "0.0f".to_string(),
        };
        let code = shader_template!(
            filter, START, oh, bias_scalar, ow, kd, sd, dd, pd, id, ih, kh, sh, dh, pt, ic, kd_kh, kw,
            sw, dw, pl, iw, w_load_fx;
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>({filter});
  float b_val = {bias_scalar};
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = slice * 4 + lane;
    if (ox >= {ow}) continue;
    float sum = b_val;
"#,
            conv3d_window!("  "),
            r#"
        for (int ic_w = 0; ic_w < {ic}; ++ic_w) {{
          int w_base = ((c * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
          for (int fx = 0; fx < {kw}; ++fx) {{
            int ix = ox * {sw} + fx * {dw} - {pl};
            if (ix < 0 || ix >= {iw}) continue;
            float src_val = args.src.Read(src_row, ic_w, ix / 4, b)[ix % 4];
            float w_val = {w_load_fx};
            sum += src_val * w_val;
          }}
        }}
      }}
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        );
        return Some(Conv3dProgram {
            direct: false,
            code,
            output_shape,
            workgroup: None,
        });
    }

    // When width <= 16, height is even, and all vertical taps are strictly in
    // bounds (so neither paired row can multiply a padded 0.0f by an Inf weight),
    // pack two output rows into one 32-pixel simdgroup tile to halve DRAM weight traffic.
    let last_v_tap = (oh as i64 - 1)
        .checked_mul(sh as i64)
        .and_then(|a| a.checked_add((kh as i64 - 1).checked_mul(dh as i64)?));
    let no_vertical_pad = pt == 0 && last_v_tap.is_some_and(|t| t < ih as i64);
    let pair_rows = sw == 1
        && no_horizontal_pad
        && no_vertical_pad
        && ow <= 16
        && oh % 2 == 0
        && (16 + kw - 1) <= 23;
    // Stage eight pixels and their immediate neighbors per fragment.
    // Full 32-pixel tiles share one row. Narrow tiles span two or four
    // complete rows so all lanes reach the same barriers.
    let same_window =
        supports_tensor_ops && same_window([ih, iw], [oh, ow], [kh, kw], [sh, sw, dh, dw, pt, pl]);
    let fragment_halos = packed_input
        && same_window
        && (matches!(ow, 8 | 16) || (ow >= 32 && ow % 32 == 0))
        && (ow >= 32 || oh % (32 / ow) == 0);
    let tile_rows = if fragment_halos && ow < 32 {
        32 / ow
    } else {
        1
    };
    let x_tiles = if pair_rows { 1 } else { (ow + 31) / 32 };
    let y_tiles_per_d = if pair_rows { oh / 2 } else { oh / tile_rows };
    // FP32 ports use vector reads through the backend layout. Require
    // complete eight-pixel fragments on that path.
    let direct_filter = sharing
        && same_window
        && direct_fragments([ic, oc], [oh, ow], packed_input)
        && [id, od, kd, pd] == [1, 1, 1, 0];
    if (float_bank || doubled) && !direct_filter || doubled && (iw % 8 != 0 || ih % 2 != 0) {
        return None;
    }
    // Each fragment covers up to eight pixels without crossing a row.
    // Four fragments form one matrix tile, including incomplete final rows.
    let fragments = (ow + 7) / 8;
    let plane_tiles = if direct_filter {
        (oh * fragments + 3) / 4
    } else {
        x_tiles * y_tiles_per_d
    };
    let y_per_batch = od * plane_tiles;
    let y_groups = batch * y_per_batch;
    let z_groups = (oc + 31) / 32;
    // Always initialize the full simdgroup_load column span (16 + kw - 1 per
    // row in pair_rows mode, 32 + kw - 1 in single-row mode) so out-of-bounds
    // columns are explicitly zeroed and never read uninitialized SRAM.
    let tile_in_row_w = if pair_rows { 16 + kw - 1 } else { 32 + kw - 1 };
    let valid_in_row_w = if pair_rows { ow + kw - 1 } else { 32 + kw - 1 };
    let row_stride = 48; // bank-conflict-free >= 24 + 23
    let src_slices = (iw + 3) / 4;
    // Narrow weights do not authorize rounding FP32 activations. Only
    // packed activation ports already have the corresponding precision.
    let use_native_half_mma = supports_tensor_ops && kw <= 3 && packed_input;
    let (sram_ty, mma_ty, zero_sram, cast_in, w_load_sram) =
        if use_native_half_mma && weight_dtype == DataType::Float16 {
            (
                "half",
                "simdgroup_half8x8",
                "half(0.0f)",
                "half",
                "as_type<half>(w_ptr[w_base + fx])",
            )
        } else if use_native_half_mma {
            (
                "bfloat",
                "simdgroup_bfloat8x8",
                "bfloat(0.0bf)",
                "bfloat",
                "as_type<bfloat>(w_ptr[w_base + fx])",
            )
        } else {
            (
                "float",
                "simdgroup_float8x8",
                "0.0f",
                "float",
                w_load_fx.as_str(),
            )
        };
    // Complete vectors in dense NCDHW storage need no BHWC staging.
    // The direct 3x3 filter path below can also handle partial vectors
    // by addressing individual half elements.
    let direct = packed_input && use_native_half_mma && iw % 4 == 0 && ow % 4 == 0;
    // In a dense pointwise convolution the entire spatial plane is one
    // matrix dimension, so row alignment does not matter. One SIMD
    // group accumulates 16 channels by up to 32 pixels. The shortest
    // plane must still admit one complete 8-column matrix load.
    if use_native_half_mma
        && k_dhw == [1; 3]
        && pads == [0; 3]
        && strides == [1; 3]
        && in_dhw == out_dhw
        && let Some(area) = od.checked_mul(oh).and_then(|n| n.checked_mul(ow))
        && area >= 8
        && ic % 8 == 0
        && oc % 16 == 0
        && bias_dtype.is_none_or(|dtype| dtype == weight_dtype)
    {
        let (load_bias, add_bias) = if bias_dtype.is_some() {
            (
                format!(
                    r#"
    // Repeat the eight biases across pixels by transposing identical rows.
    {mma_ty} bias_tile;
    simdgroup_load(bias_tile, reinterpret_cast<device const {sram_ty}*>(args.bias.GetHandle()) + o + r*8,
                   0, ulong2(0), true);"#
                ),
                " + float(bias_tile.thread_elements()[l])",
            )
        } else {
            (String::new(), "")
        };
        // Two 8-column products per group cover a half-tile remainder
        // exactly and avoid masking every iteration of the channel loop.
        let pixels = if area % 32 == 16 { 16 } else { 32 };
        let steps = pixels / 8;
        let tiles = (area - 1) / pixels + 1;
        let skip = if area % pixels == 0 {
            String::new()
        } else {
            format!("if (p + j*8 >= {area}) continue;")
        };
        let (offset, tail) = if area % 8 == 0 {
            ("j*8".to_owned(), String::new())
        } else {
            // Slide the last matrix load back into the plane. Only write
            // its new columns so neighboring groups never race.
            let remaining = area % 8;
            (
                format!("min(j*8, {area}-8-p)"),
                format!(
                    r#"
      if (p + j*8 + 8 > {area}) {{
        threadgroup {sram_ty} edge[64];
        simdgroup_store(y, edge, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = ucl::GetLocalId<0>(); i < 64; i += 32) {{
          int col = i%8 - (8-{remaining});
          if (col >= 0) yp[(r*8 + i/8)*{area} + j*8 + col] = edge[i];
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }}"#
                ),
            )
        };
        let code = format!(
            r#"
MAIN_FUNCTION($0) {{
  int gid = ucl::GetGroupId<1>();
  int b = gid / {tiles};
  int p = (gid % {tiles}) * {pixels};
  int o = ucl::GetGroupId<2>() * 16;
  device const {sram_ty}* xp = reinterpret_cast<device const {sram_ty}*>(args.src.GetHandle()) + b*{ic}*{area} + p;
  device const {sram_ty}* wp = reinterpret_cast<device const {sram_ty}*>({filter}) + o*{ic};
  device {sram_ty}* yp = reinterpret_cast<device {sram_ty}*>(args.output.GetHandle()) + (b*{oc}+o)*{area} + p;
  simdgroup_float8x8 acc[2][{steps}];
  #pragma unroll
  for (int i = 0; i < 2*{steps}; ++i) acc[i/{steps}][i%{steps}] = simdgroup_float8x8(0.0f);
  for (int c = 0; c < {ic}; c += 8) {{
    {mma_ty} wt[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) simdgroup_load(wt[r], wp + r*8*{ic} + c, {ic});
    #pragma unroll
    for (int j = 0; j < {steps}; ++j) {{
      {skip}
      {mma_ty} xt;
      simdgroup_load(xt, xp + c*{area} + {offset}, {area});
      #pragma unroll
      for (int r = 0; r < 2; ++r) simdgroup_multiply_accumulate(acc[r][j], wt[r], xt, acc[r][j]);
    }}
  }}
  #pragma unroll
  for (int r = 0; r < 2; ++r) {{{load_bias}
    #pragma unroll
    for (int j = 0; j < {steps}; ++j) {{
      {skip}
      {mma_ty} y;
      #pragma unroll
      for (int l = 0; l < 2; ++l) {{
        y.thread_elements()[l] = {sram_ty}(acc[r][j].thread_elements()[l]{add_bias});
      }}{tail}
      simdgroup_store(y, yp + r*8*{area} + j*8, {area});
    }}
  }}
}}
"#
        );
        return Some(Conv3dProgram {
            direct: true,
            code,
            output_shape,
            workgroup: Some(([32, batch * tiles, oc / 16], [32, 1, 1])),
        });
    }
    let read = |row: &str, ch: &str, sl: &str| {
        if direct {
            let rows = id * ih;
            format!(
                "float4(reinterpret_cast<device const {sram_ty}4*>(args.src.GetHandle())[((b * {ic} + {ch}) * {rows} + {row}) * {src_slices} + ({sl})])"
            )
        } else {
            format!("args.src.Read({row}, {ch}, {sl}, b)")
        }
    };
    // Padded-border IEEE-754 repair: zero-clamped `InRow` staging lets the fast
    // MMA loop run unbranched, but a padded border tap can multiply `0.0 * Inf`
    // (-> NaN) or overflow intermediate BF16/pre-bias terms (-> ±Inf) where the
    // exact masked FP32 scalar accumulation stays finite. Recompute only
    // non-finite border lanes and retain the narrow filter shader cache keys.
    // Pair identical coordinates across batches first. A spatial pair
    // must fit in one depth plane so both halves skip the same z taps.
    // Different rows mask padding instead of diverging around barriers.
    // Only pair FP32 tiles at identical coordinates across batches.
    // Sharing across adjacent columns costs more than the saved loads.
    let aligned_float = !packed_input
        && sharing
        && batch % 2 == 0
        && sw == 1
        && kw == 3
        && pl == 1
        && iw == ow
        && ow % 32 == 0
        && ic >= 32;
    // A 144 x 32 activation tile takes 18 KiB in FP32. Two exceed
    // the workgroup budget. With packed pixels spend the same 18 KiB
    // on twice the input channels when a full 128-channel output fits.
    // Keep at least as much spatial work as eight paired 64-pixel groups.
    let wide_reduction =
        packed_input && direct_filter && oc % 128 == 0 && batch * oh * fragments >= 8 * 8;
    let pair_tiles = if direct_filter {
        packed_input && !wide_reduction
    } else {
        aligned_float || (sharing && fragment_halos)
    };
    let batch_parts = if pair_tiles && batch % 2 == 0 { 2 } else { 1 };
    let spatial_parts = if pair_tiles && batch_parts == 1 && plane_tiles % 2 == 0 {
        2
    } else {
        1
    };
    let tiles_per_group = batch_parts * spatial_parts;
    let weight_rows = 8 / tiles_per_group;
    let distinct_rows = i32::from(tile_rows > 1 || (spatial_parts > 1 && x_tiles % 2 != 0));
    // The cache key covers the entire source, including the rarely
    // executed nonfinite border repair. Keep its bounds dynamic too.
    let runtime_extent = direct_filter && !packed_input;
    let extent = |value: i32, name: &str| {
        if runtime_extent {
            name.to_owned()
        } else {
            value.to_string()
        }
    };
    // A direct dot includes all nine taps even for the first and last row.
    let vertical_border = if runtime_extent {
        "oy == 0 || oy == image_h - 1 || ".to_owned()
    } else if distinct_rows != 0 || direct_filter {
        format!("oy == 0 || oy == {} || ", oh - 1)
    } else {
        String::new()
    };
    let repair_pixel = if doubled && packed_input {
        format!(
            "float(reinterpret_cast<device const {sram_ty}*>(args.src.GetHandle())[((b * {ic} + ic_w) * ({ih}/2) + src_row/2) * ({iw}/2) + ix/2])"
        )
    } else if doubled {
        "args.src.Read(src_row / 2, ic_w, ix / 8, b)[(ix / 2) % 4]".to_owned()
    } else if direct_filter && packed_input && !direct {
        format!(
            "float(reinterpret_cast<device const {sram_ty}*>(args.src.GetHandle())[((b * {ic} + ic_w) * {ih} + src_row) * {iw} + ix])"
        )
    } else {
        format!("{}[ix % 4]", read("src_row", "ic_w", "ix / 4"))
    };
    let border_repair = |vec_name: &str, base_col: &str| -> String {
        let nonfinite = if float_bank {
            format!("(as_type<uint>({vec_name}[ln]) & 0x7f800000u) == 0x7f800000u")
        } else {
            format!("!isfinite({vec_name}[ln])")
        };
        let iw = extent(iw, "image_w");
        let ih = extent(ih, "image_h");
        let ow = extent(ow, "image_w");
        let ic = extent(ic, "in_ch");
        if no_horizontal_pad {
            String::new()
        } else {
            format!(
                r#"
      for (int ln = 0; ln < 4; ++ln) {{
        int ox = ({base_col}) + ln;
        if (ox < {ow} && ({vertical_border}ox * {sw} < {pl} || ox * {sw} + {kw} - 1 - {pl} >= {iw}) && {nonfinite}) {{
          float rsum = b_val;
          for (int fz = 0; fz < {kd}; ++fz) {{
            int iz = od_idx * {sd} + fz * {dd} - {pd};
            if (iz < 0 || iz >= {id}) continue;
            for (int fy = 0; fy < {kh}; ++fy) {{
              int iy = oy * {sh} + fy * {dh} - {pt};
              if (iy < 0 || iy >= {ih}) continue;
              int src_row = iz * {ih} + iy;
              int w_row = fz * {kh} + fy;
              for (int ic_w = 0; ic_w < {ic}; ++ic_w) {{
                int w_base = ((out_oc * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
                for (int fx = 0; fx < {kw}; ++fx) {{
                  int ix = ox * {sw} + fx - {pl};
                  if (ix < 0 || ix >= {iw}) continue;
                  rsum += {repair_pixel} * ({w_load_fx});
                }}
              }}
            }}
          }}
          {vec_name}[ln] = rsum;
        }}
      }}"#
            )
        }
    };
    let repair_v0 = border_repair("v0", "s0 * 4");
    let repair_v1 = border_repair("v1", "s0 * 4 + 4");

    let limit = if direct {
        (ow / 4).to_string()
    } else {
        "args.output.Slices()".to_owned()
    };
    let [store0, store1] = [0, 1].map(|k| {
        let (row, slice) = if pair_rows {
            (format!("y{k}_out"), "sub".to_owned())
        } else {
            ("y".to_owned(), format!("s0 + {k}"))
        };
        if direct {
            let rows = od * oh;
            format!(
                "reinterpret_cast<device {sram_ty}4*>(args.output.GetHandle())[((b * {oc} + out_oc) * {rows} + {row}) * {limit} + {slice}] = {sram_ty}4(v{k});"
            )
        } else {
            format!("args.output.Write(v{k}, {row}, out_oc, {slice}, b);")
        }
    });
    // Read adjacent OIHW channels as one contiguous reduction.
    // Only the activation tile needs local staging.
    if direct_filter {
        // Packed inputs can fill the end of a spatial tile from the next
        // batch. Only the final workgroup needs padding. The packed port
        // bounds batch * height * width within the signed index range.
        let pixel_groups = if packed_input {
            1 + (batch * oh * fragments - 1) / (4 * tiles_per_group)
        } else {
            y_groups / tiles_per_group
        };
        // Keep at least eight independent pixel groups per wide channel tile.
        // FP32 staging holds 144 rows per pixel. Reuse that space
        // for 128 output rows only when the grid stays large.
        let blocks = if wide_reduction || runtime_extent && oc % 128 == 0 && pixel_groups >= 128 {
            4
        } else if oc % 64 == 0 && pixel_groups >= 8 {
            2
        } else {
            1
        };
        let channels = 32 * blocks;

        // Keep the generated comments stable for previously cached kernels.
        let storage = if float_bank { "float" } else { "half" };
        let ptr_ty = if float_bank { "float" } else { "ushort" };
        let bank_ty = if float_bank {
            "float"
        } else if weight_dtype == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };
        // With FP32 ports the physical BHWC dimensions carry the logical
        // NCHW extents. Use them as uniforms across shapes and batches.
        // Physical vectors are contiguous in batch, then height. Distribute
        // the four fragments of each spatial tile across all grid rows in
        // that order. Each (fragment, batch) pair has exactly one owner.
        // For a partial group, image_h + 1 makes even the top halo invalid
        // while keeping every lane active through the shared barriers.
        let image = if doubled { "output" } else { "src" };
        let (grid, coords) = if runtime_extent {
            (
                [128 * plane_tiles, batch, oc / channels],
                format!(
                    r#"int image_h = args.{image}.Width(), image_w = args.{image}.Channels();
  int in_ch = args.src.Height(), out_ch = args.output.Height();
  int lane = ucl::GetGroupId<1>() * 4 + sub;
  int frag_id = ucl::GetGroupId<0>() * 4 + lane / args.src.Batch();
  int frags = image_w / 8;
  int batch_id[1] = {{lane % args.src.Batch()}};
  int row[1] = {{frag_id < image_h * frags ? frag_id % image_h : image_h + 1}};
  int slice[1] = {{(frag_id / image_h) * 2}};
"#
                ),
            )
        } else {
            (
                [128, pixel_groups, oc / channels],
                format!(
                    r#"int batch_id[{tiles_per_group}], row[{tiles_per_group}], slice[{tiles_per_group}];
  #pragma unroll
  for (int tile = 0; tile < {tiles_per_group}; ++tile) {{
    int frag_id = (ucl::GetGroupId<1>() * {tiles_per_group} + tile) * 4 + sub;
    int line = frag_id / {fragments};
    batch_id[tile] = line / {oh};
    row[tile] = batch_id[tile] < {batch} ? line % {oh} : {oh} + 1;
    slice[tile] = (frag_id % {fragments}) * 2;
  }}
"#
                ),
            )
        };
        let ih = extent(ih, "image_h");
        let oh = extent(oh, "image_h");
        let ic = extent(ic, "in_ch");
        let oc_expr = extent(oc, "out_ch");
        let src_slices = extent(src_slices, "args.src.Slices()");
        // Packed rows may end inside a vector. Use scalar addresses
        // for those rows so padding cannot alias the next row.
        // The virtual eight-pixel fragment spans four source pixels.
        // Its neighbors are the final and first lanes of adjacent vectors.
        // Test padding in the expanded domain before halving coordinates.
        let (pixel_ty, load_pixels, store0, store1) = if doubled && packed_input {
            (
                format!("{sram_ty}4"),
                format!(
                    r#"
        int sx = s0 / 2;
        int base = valid ? ((b * {ic} + ic0 + channel) * ({ih}/2) + iy/2) * ({src_slices}/2) + sx : 0;
        {sram_ty}4 v = valid ? x_ptr[base] : {sram_ty}4(0);
        {sram_ty}4 a = v.xxyy, z = v.zzww;
        {sram_ty} left = valid && sx > 0 ? x_ptr[base-1].w : {zero_sram};
        {sram_ty} right = valid && sx+1 < {src_slices}/2 ? x_ptr[base+1].x : {zero_sram};
"#
                ),
                store0,
                store1,
            )
        } else if doubled {
            (
                "float4".to_owned(),
                r#"
        int sy = iy / 2, sx = s0 / 2;
        float4 v = valid ? args.src.Read(sy, ic0 + channel, sx, b) : float4(0);
        float4 a = v.xxyy, z = v.zzww;
        float left = valid && sx > 0 ? args.src.Read(sy, ic0 + channel, sx - 1, b).w : 0.0f;
        float right = valid && sx + 1 < args.src.Slices() ? args.src.Read(sy, ic0 + channel, sx + 1, b).x : 0.0f;
"#.to_owned(),store0,store1,
            )
        } else if !packed_input {
            (
                "float4".to_owned(),
                format!(
                    r#"
        float4 a = valid ? args.src.Read(iy, ic0 + channel, s0, b) : float4(0);
        float4 z = valid ? args.src.Read(iy, ic0 + channel, s0 + 1, b) : float4(0);
        float left = valid && s0 > 0 ? args.src.Read(iy, ic0 + channel, s0 - 1, b).w : 0.0f;
        float right = valid && s0 + 2 < {src_slices} ? args.src.Read(iy, ic0 + channel, s0 + 2, b).x : 0.0f;
"#
                ),
                store0,
                store1,
            )
        } else if direct {
            (
                format!("{sram_ty}4"),
                format!(
                    r#"
        int base = valid ? ((b * {ic} + ic0 + channel) * {ih} + iy) * {src_slices} + s0 : 0;
        {sram_ty}4 a = valid ? x_ptr[base] : {sram_ty}4(0);
        {sram_ty}4 z = valid && s0 + 1 < {src_slices} ? x_ptr[base + 1] : {sram_ty}4(0);
        {sram_ty} left = valid && s0 > 0 ? x_ptr[base - 1].w : {zero_sram};
        {sram_ty} right = valid && s0 + 2 < {src_slices} ? x_ptr[base + 2].x : {zero_sram};
"#
                ),
                store0,
                format!("if (s0 + 1 < {src_slices}) {{ {store1} }}"),
            )
        } else {
            let store = |k| {
                format!(
                    r#"
      #pragma unroll
      for (int lane=0; lane<4; ++lane) {{
        int ox = (s0 + {k})*4 + lane;
        if (ox < {ow}) {{
          int dst = ((b * {oc} + out_oc) * {oh} + y) * {ow} + ox;
          reinterpret_cast<device {sram_ty}*>(args.output.GetHandle())[dst] = {sram_ty}(v{k}[lane]);
        }}
      }}"#
                )
            };
            (
                sram_ty.to_owned(),
                format!(
                    r#"
        int ox = s0 * 4;
        int base = valid ? ((b * {ic} + ic0 + channel) * {ih} + iy) * {iw} + ox : 0;
        {sram_ty}4 a(0), z(0);
        #pragma unroll
        for (int i=0; i<4; ++i) {{
          if (valid && ox+i < {iw}) a[i] = x_ptr[base+i];
          if (valid && ox+i+4 < {iw}) z[i] = x_ptr[base+i+4];
        }}
        {sram_ty} left = valid && ox > 0 ? x_ptr[base-1] : {zero_sram};
        {sram_ty} right = valid && ox+8 < {iw} ? x_ptr[base+8] : {zero_sram};
"#
                ),
                store(0),
                store(1),
            )
        };
        // Each half stages 16 channels by 32 pixels. Split the halves
        // over input channels, filter rows or spatial tiles respectively.
        let staged_channels = if wide_reduction { 32 } else { 16 };
        let reduction = staged_channels * 9;
        let (tile, first_row, row_step) = if wide_reduction {
            ("0", "0", 1)
        } else if tiles_per_group == 1 {
            ("0", "ch / 16", 2)
        } else {
            ("ch / 16", "0", 1)
        };
        let pixels = 32 * tiles_per_group;
        let slices = 8 * tiles_per_group;
        let code = format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int ch = tid / 4;
  int sub = tid % 4;
  int oc0 = ucl::GetGroupId<2>() * {channels};
  int od_idx = 0;
  {coords}  device const {ptr_ty}* w_ptr = reinterpret_cast<device const {ptr_ty}*>({filter});
  device const {pixel_ty}* x_ptr = reinterpret_cast<device const {pixel_ty}*>(args.src.GetHandle());
  alignas(16) threadgroup {sram_ty}4 X[{staged_channels}][9][{slices}];
  using Bank = tensor<device {bank_ty}, dextents<int32_t, 2>, tensor_inline>;
  auto bank = Bank(reinterpret_cast<device {bank_ty}*>({filter}), dextents<int32_t, 2>({ic}*9, {oc_expr}));
  using Matrix = tensor<threadgroup {sram_ty}, dextents<int32_t, 2>, tensor_inline>;
  auto shape = dextents<int32_t, 2>({pixels}, {channels});
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({channels}, {pixels}, {reduction}, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto acc = mm.get_destination_cooperative_tensor<Bank, Matrix, float>();
  for (int i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }}
  for (int ic0 = 0; ic0 < {ic}; ic0 += {staged_channels}) {{
    int channel = ch % {staged_channels};
    {{
      int tile = {tile};
      #pragma unroll
      for (int fy = {first_row}; fy < 3; fy += {row_step}) {{
        int b = batch_id[tile], s0 = slice[tile];
        int col = 8 * tile + 2 * sub;
        int iy = row[tile] + fy - 1;
        bool valid = iy >= 0 && iy < {ih};
{load_pixels}
        X[channel][3*fy][col] = {sram_ty}4(left, a.xyz);
        X[channel][3*fy][col + 1] = {sram_ty}4(a.w, z.xyz);
        X[channel][3*fy+1][col] = a;
        X[channel][3*fy+1][col + 1] = z;
        X[channel][3*fy+2][col] = {sram_ty}4(a.yzw, z.x);
        X[channel][3*fy+2][col + 1] = {sram_ty}4(z.yzw, right);
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    auto weights = bank.slice(ic0 * 9, oc0);
    auto pixels = Matrix(reinterpret_cast<threadgroup {sram_ty}*>(&X[0][0][0]), dextents<int32_t, 2>({pixels}, {reduction}));
    mm.run(weights, pixels, acc);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  // The final workgroup barrier retired all pixel reads. The FP32
  // result uses at most 128 of the {reduction} {storage} rows per pixel.
  threadgroup float4* C = reinterpret_cast<threadgroup float4*>(&X[0][0][0]);
  auto dst = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      reinterpret_cast<threadgroup float*>(C), shape);
  acc.store(dst);
  ucl::SyncThreads<WorkGroup, Local>();
  for (int block = 0; block < {blocks}; ++block) {{
    int local_oc = ch + 32 * block;
    int out_oc = oc0 + local_oc;
    float b_val = {bias_epilogue};
    #pragma unroll
    for (int tile = 0; tile < {tiles_per_group}; ++tile) {{
      int b = batch_id[tile], s0 = slice[tile], y = row[tile], oy = y;
      if (y >= {oh}) continue;
      int index = local_oc * {slices} + 8 * tile + 2 * sub;
      float4 v0 = C[index] + b_val;{repair_v0}
      float4 v1 = C[index + 1] + b_val;{repair_v1}
      {store0}
      {store1}
    }}
  }}
}}
"#
        );
        return Some(Conv3dProgram {
            direct: packed_input,
            code,
            output_shape,
            workgroup: Some((grid, [128, 1, 1])),
        });
    }
    let mut grid = [128 * tiles_per_group, y_groups / tiles_per_group, z_groups];
    let code = if (use_native_half_mma || sw == 2 || aligned_float) && !pair_rows {
        let [prev, center, next, halo] =
            ["sl-1", "sl", "sl+1", "sl+2"].map(|sl| read("src_row", "ic_load", sl));
        // At most three filter planes keep the FP32 fallback under 32 KiB.
        let (tile_in_row_w, load_steps, pitch, tap, [lane0, lane1, lane2, lane3]) =
            staged_columns(sw, kw);
        let (stage, pitch, step) = if aligned_float {
            (aligned_stage("[part]", src_slices, "b"), 36, 8)
        } else if fragment_halos {
            (
                format!(
                    r#"
        int sl = (ox0 >> 2) + (sub * 2) % {src_slices};
        int start = sub * 12;
        bool valid = ch_valid && iy >= 0 && iy < {ih};
        float4 left = valid ? {center} : float4(0.0f);
        float4 right = valid ? {next} : float4(0.0f);
        InRow[part][ch_local][start] = (valid && sl > 0) ? {cast_in}({prev}.w) : {zero_sram};
        InRow[part][ch_local][start+9] = (valid && sl+2 < {src_slices}) ? {cast_in}({halo}.x) : {zero_sram};
        #pragma unroll
        for(int k=0;k<4;++k) {{
          InRow[part][ch_local][start+1+k] = {cast_in}(left[k]);
          InRow[part][ch_local][start+5+k] = {cast_in}(right[k]);
        }}"#
                ),
                48,
                12,
            )
        } else {
            (
                format!(
                    r#"
        #pragma unroll
        for (int s_step = 0; s_step < {load_steps}; ++s_step) {{
          int sl = s_first + sub + s_step * 4;
          float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
              ? {center}
              : float4(0.0f);
          int ix0 = sl * 4;
          int p0 = ix0 - ix_start;
          if (p0 >= 0 && p0 < {tile_in_row_w}) InRow[part][ch_local][{lane0}] = (ix0 >= 0 && ix0 < {iw}) ? {cast_in}(v.x) : {zero_sram};
          if (p0 + 1 >= 0 && p0 + 1 < {tile_in_row_w}) InRow[part][ch_local][{lane1}] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? {cast_in}(v.y) : {zero_sram};
          if (p0 + 2 >= 0 && p0 + 2 < {tile_in_row_w}) InRow[part][ch_local][{lane2}] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? {cast_in}(v.z) : {zero_sram};
          if (p0 + 3 >= 0 && p0 + 3 < {tile_in_row_w}) InRow[part][ch_local][{lane3}] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? {cast_in}(v.w) : {zero_sram};
        }}
"#
                ),
                pitch,
                8,
            )
        };
        let (spatial_axis, channel_axis) = if aligned_float {
            grid.swap(1, 2);
            (2, 1)
        } else {
            (1, 2)
        };
        let [offset1, offset2, offset3] = [step, 2 * step, 3 * step];
        shader_template!(
            filter, spatial_axis, channel_axis, y_per_batch, x_tiles, pl, oh, sram_ty, kw, oc, kd, sd, dd, pd, id, ih, kh, sh, dh,
            pt, ic, kd_kh, w_load_sram, zero_sram, mma_ty, bias_epilogue, repair_v0, repair_v1, sw, pitch, tap,
            tiles_per_group, spatial_parts, batch_parts, weight_rows, distinct_rows, stage, offset1, offset2, offset3, tile_rows, ow, limit, store0, store1;
            r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetLocalId<0>() / 128;
  int tid = ucl::GetLocalId<0>() % 128;
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<{spatial_axis}>() * {spatial_parts} + part % {spatial_parts};
  int b = (group_y / {y_per_batch}) * {batch_parts} + part / {spatial_parts};
  int local_y = group_y % {y_per_batch};
  int y = (local_y / {x_tiles}) * {tile_rows} + ({tile_rows} > 1 ? ((tid & 3) * 8) / {ow} : 0);
  int x_tile = local_y % {x_tiles};
  int ox0 = x_tile * 32;
  int ix_start = ox0 * {sw} - {pl};
  int s_first = (ix_start >= 0) ? (ix_start / 4) : -(((-ix_start) + 3) / 4);
  int oc0 = ucl::GetGroupId<{channel_axis}>() * 32;
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>({filter});

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup {sram_ty} InRow[{tiles_per_group}][32][{pitch}];
  threadgroup {sram_ty} Ws[{kw}][32][36];
  threadgroup float OutTile[{tiles_per_group}][32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

"#,
            conv3d_window!("", "if ({distinct_rows} == 0 && (iy < 0 || iy >= {ih})) continue;"),
            r#"
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
{stage}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        #pragma unroll
        for (int r = 0; r < {weight_rows}; ++r) {{
          int wi = sg * 8 + part * {weight_rows} + r;
          int oc_r = oc0 + wi;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              Ws[fx][wi][lane] = {w_load_sram};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              Ws[fx][wi][lane] = {zero_sram};
            }}
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            {mma_ty} w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[fx][sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[part][kk][{tap} + 0], {pitch});
            simdgroup_load(x1, &InRow[part][kk][{tap} + {offset1}], {pitch});
            simdgroup_load(x2, &InRow[part][kk][{tap} + {offset2}], {pitch});
            simdgroup_load(x3, &InRow[part][kk][{tap} + {offset3}], {pitch});
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
  }}

  simdgroup_store(c0, &OutTile[part][sg * 8][0], 36);
  simdgroup_store(c1, &OutTile[part][sg * 8][8], 36);
  simdgroup_store(c2, &OutTile[part][sg * 8][16], 36);
  simdgroup_store(c3, &OutTile[part][sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int s0 = (ox0 >> 2) + ({tile_rows} > 1 ? (sub * 2) % (({ow}+3)/4) : sub * 2);
    int p0 = sub * 8;
    if (s0 < {limit}) {{
      float4 v0 = float4(OutTile[part][ch_local][p0], OutTile[part][ch_local][p0 + 1], OutTile[part][ch_local][p0 + 2], OutTile[part][ch_local][p0 + 3]) + b_val;{repair_v0}
      {store0}
    }}
    if (s0 + 1 < {limit}) {{
      float4 v1 = float4(OutTile[part][ch_local][p0 + 4], OutTile[part][ch_local][p0 + 5], OutTile[part][ch_local][p0 + 6], OutTile[part][ch_local][p0 + 7]) + b_val;{repair_v1}
      {store1}
    }}
  }}
}}
"#
        )
    } else if pair_rows {
        let [row0, row1] = ["src_row0", "src_row1"].map(|row| read(row, "ic_load", "sl"));
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<1>();
  int b = group_y / {y_per_batch};
  int local_y = group_y % {y_per_batch};
  int od_idx = local_y / {y_tiles_per_d};
  int oy0 = (local_y % {y_tiles_per_d}) * 2;
  int oc0 = ucl::GetGroupId<2>() * 32;
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>({filter});

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][48];
  threadgroup float Ws[32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

  for (int fz = 0; fz < {kd}; ++fz) {{
    int iz = od_idx * {sd} + fz * {dd} - {pd};
    if (iz < 0 || iz >= {id}) continue;
    int z_src_base = iz * {ih};
    int z_w_base = fz * {kh};
    for (int fy = 0; fy < {kh}; ++fy) {{
      int iy0 = oy0 * {sh} + fy * {dh} - {pt};
      int iy1 = (oy0 + 1) * {sh} + fy * {dh} - {pt};
      bool y0_valid = iy0 >= 0 && iy0 < {ih};
      bool y1_valid = iy1 >= 0 && iy1 < {ih};
      if (!y0_valid && !y1_valid) continue;
      int src_row0 = z_src_base + iy0;
      int src_row1 = z_src_base + iy1;
      int w_row = z_w_base + fy;
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
        // Row 0 -> InRow[ch][0..23], Row 1 -> InRow[ch][24..47]
        // Initialize every column in [0, tile_in_row_w) so simdgroup_load never
        // reads uninitialized threadgroup memory even when ow < 16.
        #pragma unroll
        for (int s_step = 0; s_step < 2; ++s_step) {{
          int sl = sub + s_step * 4;
          int p0 = sl * 4;
          float4 v0 = (ch_valid && y0_valid && sl < {src_slices})
              ? {row0}
              : float4(0.0f);
          float4 v1 = (ch_valid && y1_valid && sl < {src_slices})
              ? {row1}
              : float4(0.0f);
          if (p0 < {tile_in_row_w}) {{
            bool ok = p0 < {valid_in_row_w} && p0 < {iw};
            InRow[ch_local][p0] = ok ? v0.x : 0.0f;
            InRow[ch_local][24 + p0] = ok ? v1.x : 0.0f;
          }}
          if (p0 + 1 < {tile_in_row_w}) {{
            bool ok = p0 + 1 < {valid_in_row_w} && p0 + 1 < {iw};
            InRow[ch_local][p0 + 1] = ok ? v0.y : 0.0f;
            InRow[ch_local][24 + p0 + 1] = ok ? v1.y : 0.0f;
          }}
          if (p0 + 2 < {tile_in_row_w}) {{
            bool ok = p0 + 2 < {valid_in_row_w} && p0 + 2 < {iw};
            InRow[ch_local][p0 + 2] = ok ? v0.z : 0.0f;
            InRow[ch_local][24 + p0 + 2] = ok ? v1.z : 0.0f;
          }}
          if (p0 + 3 < {tile_in_row_w}) {{
            bool ok = p0 + 3 < {valid_in_row_w} && p0 + 3 < {iw};
            InRow[ch_local][p0 + 3] = ok ? v0.w : 0.0f;
            InRow[ch_local][24 + p0 + 3] = ok ? v1.w : 0.0f;
          }}
        }}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        float w_reg[8][{kw}];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
          int oc_r = oc0 + sg * 8 + r;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = {w_load_fx};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = 0.0f;
            }}
          }}
        }}
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int r = 0; r < 8; ++r) {{
            Ws[sg * 8 + r][lane] = w_reg[r][fx];
          }}
          ucl::SyncThreads<WorkGroup, Local>();
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_float8x8 w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], {row_stride});
            simdgroup_load(x1, &InRow[kk][fx + 8], {row_stride});
            simdgroup_load(x2, &InRow[kk][24 + fx + 0], {row_stride});
            simdgroup_load(x3, &InRow[kk][24 + fx + 8], {row_stride});
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
          ucl::SyncThreads<WorkGroup, Local>();
        }}
      }}
    }}
  }}

  simdgroup_store(c0, &Ws[sg * 8][0], 36);
  simdgroup_store(c1, &Ws[sg * 8][8], 36);
  simdgroup_store(c2, &Ws[sg * 8][16], 36);
  simdgroup_store(c3, &Ws[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int y0_out = od_idx * {oh} + oy0;
    int y1_out = y0_out + 1;
    if (sub < {limit}) {{
      int p0 = sub * 4;
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;
      {store0}
      float4 v1 = float4(Ws[ch_local][16 + p0], Ws[ch_local][16 + p0 + 1], Ws[ch_local][16 + p0 + 2], Ws[ch_local][16 + p0 + 3]) + b_val;
      {store1}
    }}
  }}
}}
"#
        )
    } else {
        // Run adjacent output-channel tiles over the same FP32 input
        // window before advancing through the spatial plane. This improves
        // cache reuse without changing the reduction order or storage.
        // A single batch cannot share filters across items. Instead, let
        // eight SIMD groups consume the same 32-channel input window.
        // InRow and Ws need (32*44 + 64*36)*4 bytes, within the FP32
        // sharing budget. Only use complete pairs of output tiles.
        let channels =
            if sharing && !packed_input && batch == 1 && can_share_fp32_window(kw, ic, ow, oc) {
                grid[0] *= 2;
                grid[2] /= 2;
                64
            } else {
                32
            };
        grid.swap(1, 2);
        // Stage the 32 interior pixels with two vector reads per thread.
        // Only the outside lanes fetch the two neighboring pixels.
        let stage = if kw == 3 && pl == 1 && iw == ow && ow % 32 == 0 {
            aligned_stage("", src_slices, "b")
        } else {
            format!(
                r#"
        #pragma unroll
        for (int s_step = 0; s_step < 3; ++s_step) {{
          int sl = s_first + sub + s_step * 4;
          float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
              ? args.src.Read(src_row, ic_load, sl, b)
              : float4(0.0f);
          int ix0 = sl * 4;
          int p0 = ix0 - ix_start;
          if (p0 >= 0 && p0 < {tile_in_row_w}) InRow[ch_local][p0] = (ix0 >= 0 && ix0 < {iw}) ? v.x : 0.0f;
          if (p0 + 1 >= 0 && p0 + 1 < {tile_in_row_w}) InRow[ch_local][p0 + 1] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? v.y : 0.0f;
          if (p0 + 2 >= 0 && p0 + 2 < {tile_in_row_w}) InRow[ch_local][p0 + 2] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? v.z : 0.0f;
          if (p0 + 3 >= 0 && p0 + 3 < {tile_in_row_w}) InRow[ch_local][p0 + 3] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? v.w : 0.0f;
        }}
"#
            )
        };
        // Only the first four SIMD groups populate InRow. All groups
        // reach the existing workgroup barriers at the first and last tap.
        let stage = if channels == 64 {
            format!("        if (tid < 128) {{\n{stage}        }}")
        } else {
            stage
        };
        shader_template!(
            filter, y_per_batch, x_tiles, pl, oh, oc, kd, sd, dd, pd, id, ih, kh, sh, dh, pt, ic,
            channels, stage, kw, kd_kh, w_load_fx, bias_epilogue, repair_v0,
            repair_v1;
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<2>();
  int b = group_y / {y_per_batch};
  int local_y = group_y % {y_per_batch};
  int y = local_y / {x_tiles};
  int x_tile = local_y % {x_tiles};
  int ox0 = x_tile * 32;
  int ix_start = ox0 - {pl};
  int s_first = (ix_start >= 0) ? (ix_start / 4) : -(((-ix_start) + 3) / 4);
  int oc0 = ucl::GetGroupId<1>() * {channels};
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>({filter});

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][44];
  threadgroup float Ws[{channels}][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

"#,
            conv3d_window!(""),
            r#"
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
{stage}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        float w_reg[8][{kw}];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
          int oc_r = oc0 + sg * 8 + r;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = {w_load_fx};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = 0.0f;
            }}
          }}
        }}
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int r = 0; r < 8; ++r) {{
            Ws[sg * 8 + r][lane] = w_reg[r][fx];
          }}
          // InRow spans the workgroup. Each SIMD group owns disjoint
          // rows of Ws, so only the first and last taps fence InRow.
          if (fx == 0) ucl::SyncThreads<WorkGroup, Local>();
          else simdgroup_barrier(mem_flags::mem_threadgroup);
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_float8x8 w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], 44);
            simdgroup_load(x1, &InRow[kk][fx + 8], 44);
            simdgroup_load(x2, &InRow[kk][fx + 16], 44);
            simdgroup_load(x3, &InRow[kk][fx + 24], 44);
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
          if (fx + 1 == {kw}) ucl::SyncThreads<WorkGroup, Local>();
          else simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
      }}
    }}
  }}

  simdgroup_store(c0, &Ws[sg * 8][0], 36);
  simdgroup_store(c1, &Ws[sg * 8][8], 36);
  simdgroup_store(c2, &Ws[sg * 8][16], 36);
  simdgroup_store(c3, &Ws[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int s0 = (ox0 >> 2) + sub * 2;
    int p0 = sub * 8;
    if (s0 < args.output.Slices()) {{
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;{repair_v0}
      args.output.Write(v0, y, out_oc, s0, b);
    }}
    if (s0 + 1 < args.output.Slices()) {{
      float4 v1 = float4(Ws[ch_local][p0 + 4], Ws[ch_local][p0 + 5], Ws[ch_local][p0 + 6], Ws[ch_local][p0 + 7]) + b_val;{repair_v1}
      args.output.Write(v1, y, out_oc, s0 + 1, b);
    }}
  }}
}}
"#
        )
    };
    Some(Conv3dProgram {
        direct,
        code,
        output_shape,
        workgroup: Some((grid, [grid[0] as u32, 1, 1])),
    })
}

impl Conv3dProgram {
    pub(in super::super) fn emit(
        &self,
        builder: &mut Builder<'_>,
        input: Value,
        weights: Value,
        bias: Option<Value>,
    ) -> Result<Value> {
        let mut ports = vec![(c"src", input), (c"weights", weights)];
        if let Some(value) = bias {
            ports.push((c"bias", value));
        }
        match self.workgroup {
            Some((grid, group)) if self.direct => {
                let words = self.output_shape.iter().product::<i32>() / 2;
                builder.named_word_shader_workgroup(
                    &ports,
                    [1, 1, 1, words],
                    grid,
                    group,
                    &self.code,
                )
            }
            Some((grid, group)) => {
                builder.named_shader_workgroup(&ports, self.output_shape, grid, group, &self.code)
            }
            None => builder.named_shader(&ports, self.output_shape, &self.code),
        }
    }
}
