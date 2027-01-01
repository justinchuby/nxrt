//! NCHW window and convolution shaders used by Drift regions.

use nxrt_ep_api::Result;

use super::builder::{Builder, Value};
use crate::lowering_binary::ElementwiseOperation;

/// Emit unrolled `float4` slice-cached, weight-hoisted inner accumulation for
/// contiguous horizontal convolution (`sw == 1 && dw == 1 && kw <= 9 && pl >= 0`).
///
/// For output `slice` (`ox = 4*slice + 0..3`), all `kw * 4` horizontal taps read
/// from only `((offset0 + kw + 2) / 4) + 1` contiguous `float4` source slices
/// (e.g. 3 loads for both `kw=3, pl=1` and `kw=7, pl=3`) and `(kw + 3) / 4`
/// weight `float4` loads. Padded lanes are masked to `0.0f` on BOTH source and
/// weight via loop-invariant branchless predicates so there is zero warp
/// divergence and `0.0 * Inf/NaN` weights on padded taps never produce NaN.
fn emit_contiguous_width_taps(
    iw: i32,
    kw: i32,
    pl: i32,
    src_row: &str,
    w_row: &str,
    w_batch: &str,
) -> (i32, String, String) {
    let left_pad_slices = (pl + 3) / 4;
    let offset0 = 4 * left_pad_slices - pl;
    let n_slices = (offset0 + kw + 2) / 4 + 1;
    let src_slices = (iw + 3) / 4;
    let tail = iw % 4;
    let w_slices = (kw + 3) / 4;
    let lanes = ["x", "y", "z", "w"];

    let mut mask_decls = String::new();
    for fx in 0..kw {
        for lane in 0..4 {
            let off = lane + fx - pl;
            mask_decls.push_str(&format!(
                "  bool m_{fx}_{lane} = (4 * slice + ({off}) >= 0) && (4 * slice + ({off}) < {iw});\n"
            ));
        }
    }

    let mut body = String::new();
    for k in 0..n_slices {
        body.push_str(&format!(
            "        int s{k} = base_slice + {k};\n        float4 sv{k} = (s{k} >= 0 && s{k} < {src_slices}) ? args.src.Read({src_row}, channel, s{k}, b) : ucl::Init<float4>(0.0f);\n"
        ));
        if tail != 0 {
            let masked = match tail {
                1 => format!("ucl::Init<float4>(sv{k}.x, 0.0f, 0.0f, 0.0f)"),
                2 => format!("ucl::Init<float4>(sv{k}.x, sv{k}.y, 0.0f, 0.0f)"),
                _ => format!("ucl::Init<float4>(sv{k}.x, sv{k}.y, sv{k}.z, 0.0f)"),
            };
            body.push_str(&format!(
                "        if (s{k} == {}) sv{k} = {masked};\n",
                src_slices - 1
            ));
        }
    }
    for ws in 0..w_slices {
        body.push_str(&format!(
            "        float4 w{ws} = args.weights.Read({w_row}, local, {ws}, {w_batch});\n"
        ));
    }
    for fx in 0..kw {
        let pos = offset0 + fx;
        let si = pos / 4;
        let rem = pos % 4;
        let ws = fx / 4;
        let wl = lanes[(fx % 4) as usize];
        let v_expr = match rem {
            0 => format!("sv{si}"),
            1 => format!(
                "ucl::Init<float4>(sv{si}.y, sv{si}.z, sv{si}.w, sv{}.x)",
                si + 1
            ),
            2 => format!(
                "ucl::Init<float4>(sv{si}.z, sv{si}.w, sv{}.x, sv{}.y)",
                si + 1,
                si + 1
            ),
            _ => format!(
                "ucl::Init<float4>(sv{si}.w, sv{}.x, sv{}.y, sv{}.z)",
                si + 1,
                si + 1,
                si + 1
            ),
        };
        body.push_str(&format!(
            "        {{ float wt = w{ws}.{wl}; result += ({v_expr}) * ucl::Init<float4>(m_{fx}_0 ? wt : 0.0f, m_{fx}_1 ? wt : 0.0f, m_{fx}_2 ? wt : 0.0f, m_{fx}_3 ? wt : 0.0f); }}\n"
        ));
    }
    (left_pad_slices, mask_decls, body)
}

pub(super) fn convolution(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    output: [i32; 4],
    [sh, sw, dh, dw, pt, pl, _, _]: [i32; 8],
    transposed: bool,
) -> Result<Value> {
    let [batch, input_channels, ih, iw] = input.shape();
    let [_, weight_channels, kh, kw] = weights.shape();
    let [_, filters, oh, ow] = output;
    let (in_group, out_group) = if transposed {
        (
            input_channels / (filters / weight_channels),
            weight_channels,
        )
    } else {
        (
            weight_channels,
            filters / (input_channels / weight_channels),
        )
    };
    // Pointwise 1x1 non-transposed ungrouped Conv is an exact zero-copy GEMM:
    // weights [1, 1, OC, IC] x input [1, 1, IC, H*W] -> output [1, OC, H, W].
    if !transposed
        && batch == 1
        && in_group == input_channels
        && out_group == filters
        && kh == 1
        && kw == 1
        && sh == 1
        && sw == 1
        && pt == 0
        && pl == 0
        && ih == oh
        && iw == ow
        && let Some(spatial) = ih.checked_mul(iw)
    {
        let w_mat = builder.reshape(weights, [1, 1, filters, input_channels])?;
        let x_mat = builder.reshape(input, [1, 1, input_channels, spatial])?;
        let y_mat = builder.batched_matmul(w_mat, x_mat, [1, 1, filters, spatial])?;
        return builder.reshape(y_mat, output);
    }

    // 1D ungrouped ConvTranspose (e.g. Oobleck/AVAE audio vocoders) lowers to
    // one GPU GEMM `W^T [OC*kw, IC] x X [IC, L] -> col [OC, kw, L]` followed by
    // a lightweight `ceil(kw/sw)`-tap col2im fold, replacing O(IC * kw/sw) inner
    // scalar loops with tiled Metal GEMM.
    if transposed
        && batch == 1
        && in_group == input_channels
        && out_group == filters
        && kh == 1
        && sh == 1
        && dh == 1
        && dw == 1
        && pt == 0
        && ih == 1
        && oh == 1
        && let Some(oc_kw) = filters.checked_mul(kw)
        && oc_kw.checked_mul(iw).is_some_and(|n| n <= 32_000_000)
    {
        let w_flat = builder.reshape(weights, [1, 1, input_channels, oc_kw])?;
        let w_t = builder.transpose(w_flat, [0, 1, 3, 2], [1, 1, oc_kw, input_channels])?;
        let x_mat = builder.reshape(input, [1, 1, input_channels, iw])?;
        let col_mat = builder.batched_matmul(w_t, x_mat, [1, 1, oc_kw, iw])?;
        let col = builder.reshape(col_mat, [1, filters, kw, iw])?;
        let col2im = format!(
            r#"{START}
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = 4 * slice + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix = (x_pad - kx0) / {sw};
    float sum = 0.0f;
    for (int kx = kx0; kx < {kw}; kx += {sw}) {{
      if (ix < 0) break;
      if (ix < {iw}) {{
        sum += args.col.Read(kx, c, ix / 4, 0)[ix % 4];
      }}
      ix -= 1;
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        );
        return builder.named_shader([(c"col", col)], output, &col2im);
    }

    let code = if transposed && dh == 1 && dw == 1 {
        // Hoist per-lane stride residue (`kx0`) and starting source index (`ix0`)
        // outside the `in_group` loop using scalar registers (no local arrays to
        // avoid GPU stack spills), eliminating inner-loop integer division/modulo.
        format!(
            r#"{START}
  int y_pad = y + {pt};
  int ky0 = (y_pad >= 0) ? (y_pad % {sh}) : (({sh} - ((-y_pad) % {sh})) % {sh});
  int group = c / {out_group};
  int filter_channel = c % {out_group};
  for (int lane = 0; lane < 4; ++lane) {{
    int x = 4 * slice + lane;
    if (x >= args.output.Channels()) continue;
    int x_pad = x + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix0 = (x_pad - kx0) / {sw};
    float sum = 0.0f;
    for (int local = 0; local < {in_group}; ++local) {{
      int channel = group * {in_group} + local;
      for (int ky = ky0; ky < {kh}; ky += {sh}) {{
        int yh = y_pad - ky;
        if (yh < 0) break;
        int iy = yh / {sh};
        if (iy >= args.src.Width()) continue;
        int ix = ix0;
        for (int kx = kx0; kx < {kw}; kx += {sw}) {{
          if (ix < 0) break;
          if (ix < args.src.Channels()) {{
            float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
            float weight = args.weights.Read(ky, filter_channel, kx / 4, channel)[kx % 4];
            sum += source_value * weight;
          }}
          ix -= 1;
        }}
      }}
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else if !transposed && sw == 1 && dw == 1 && kw <= 9 && pl >= 0 {
        let (left_pad_slices, mask_decls, tap_body) =
            emit_contiguous_width_taps(iw, kw, pl, "iy", "ky", "c");
        format!(
            r#"{START}
  int group = c / {out_group};
  int base_slice = slice - {left_pad_slices};
{mask_decls}  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int iy = y * {sh} + ky * {dh} - {pt};
      if (iy < 0 || iy >= {ih}) continue;
{tap_body}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else if !transposed {
        // Weight-hoisted general 1D/2D Conv: read each weight once across all 4 output lanes.
        format!(
            r#"{START}
  int group = c / {out_group};
  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int iy = y * {sh} + ky * {dh} - {pt};
      if (iy < 0 || iy >= args.src.Width()) continue;
      for (int kx = 0; kx < {kw}; ++kx) {{
        float weight = args.weights.Read(ky, local, kx / 4, c)[kx % 4];
        for (int lane = 0; lane < 4; ++lane) {{
          int x = 4 * slice + lane;
          if (x >= args.output.Channels()) continue;
          int ix = x * {sw} + kx * {dw} - {pl};
          if (ix < 0 || ix >= args.src.Channels()) continue;
          float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
          result[lane] += source_value * weight;
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else {
        format!(
            r#"{START}
  int group = c / {out_group};
  int filter_channel = c % {out_group};
  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int yh = y + {pt} - ky * {dh};
      if (yh < 0 || yh % {sh} != 0) continue;
      int iy = yh / {sh};
      if (iy >= args.src.Width()) continue;
      for (int kx = 0; kx < {kw}; ++kx) {{
        float weight = args.weights.Read(ky, filter_channel, kx / 4, channel)[kx % 4];
        for (int lane = 0; lane < 4; ++lane) {{
          int x = 4 * slice + lane;
          if (x >= args.output.Channels()) continue;
          int xw = x + {pl} - kx * {dw};
          if (xw < 0 || xw % {sw} != 0) continue;
          int ix = xw / {sw};
          if (ix >= args.src.Channels()) continue;
          float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
          result[lane] += source_value * weight;
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    };
    builder.named_shader([(c"src", input), (c"weights", weights)], output, &code)
}

pub(super) struct Conv3dProgram {
    pub(super) direct: bool,
    code: String,
    output_shape: [i32; 4],
    workgroup: Option<([i32; 3], [u32; 3])>,
}

/// Emit the depth/height bounds and offsets used by one output row.
/// Preserve indentation in the source used as a shader cache key.
macro_rules! conv3d_window {
    ($indent:literal) => {
        conv3d_window!($indent, "if (iy < 0 || iy >= {ih}) continue;")
    };
    ($indent:literal, $skip:literal) => {
        concat!(
            $indent,
            "  for (int fz = 0; fz < {kd}; ++fz) {{\n",
            $indent,
            "    int iz = od_idx * {sd} + fz * {dd} - {pd};\n",
            $indent,
            "    if (iz < 0 || iz >= {id}) continue;\n",
            $indent,
            "    int z_src_base = iz * {ih};\n",
            $indent,
            "    int z_w_base = fz * {kh};\n",
            $indent,
            "    for (int fy = 0; fy < {kh}; ++fy) {{\n",
            $indent,
            "      int iy = oy * {sh} + fy * {dh} - {pt};\n",
            $indent,
            "      ",
            $skip,
            "\n",
            $indent,
            "      int src_row = z_src_base + iy;\n",
            $indent,
            r#"      int w_row = z_w_base + fy;"#
        )
    };
}

#[test]
fn fp32_paired_windows_require_complete_vectors_and_shared_storage() {
    assert!(!float_filter_sharing(false, 32768));
    assert!(!float_filter_sharing(true, 32255));
    assert!(float_filter_sharing(true, 32256));
    for (batch, width, channels, enabled, paired) in [
        (2, 32, 32, true, true),
        (4, 96, 35, true, true),
        (3, 64, 32, true, false),
        (2, 63, 32, true, false),
        (2, 64, 3, true, false),
        (2, 64, 32, false, false),
    ] {
        let program = flat_filter_program(
            true,
            true,
            enabled,
            batch,
            channels,
            None,
            nxrt_ir::DataType::Float16,
            false,
            ConvInput::Float,
            [1, 5, width],
            [1, 3, 3],
            [1, 5, width],
            [1; 3],
            [1; 3],
            [0, 1, 1],
            33,
        )
        .unwrap();
        let parts = if paired { 2 } else { 1 };
        let (grid, group) = program.workgroup.unwrap();
        assert_eq!(
            grid,
            [128 * parts, 2, batch * 5 * ((width + 31) / 32) / parts]
        );
        assert_eq!(group, [128 * parts as u32, 1, 1]);
        assert_eq!(program.code.contains("InRow[2][32][36]"), paired);
        assert!(program.code.contains("simdgroup_float8x8"));
    }
}

#[test]
fn fp32_window_sharing_requires_complete_output_tile_pairs() {
    for (batch, width, oc, sharing, paired) in [
        (1, 32, 64, true, true),
        (1, 65, 128, true, true),
        (1, 64, 96, true, false),
        (1, 31, 64, true, false),
        (1, 64, 64, false, false),
        (3, 65, 64, true, false),
    ] {
        let p = flat_filter_program(
            true,
            true,
            sharing,
            batch,
            35,
            None,
            nxrt_ir::DataType::BFloat16,
            false,
            ConvInput::Float,
            [1, 5, width],
            [1, 3, 3],
            [1, 5, width],
            [1; 3],
            [1; 3],
            [0, 1, 1],
            oc,
        )
        .unwrap();
        let channels = if paired { 64 } else { 32 };
        let (grid, group) = p.workgroup.unwrap();
        assert_eq!(
            grid,
            [4 * channels, oc / channels, batch * 5 * ((width + 31) / 32)]
        );
        assert_eq!(group, [(4 * channels) as u32, 1, 1]);
        assert_eq!(p.code.contains("if (tid < 128)"), paired);
        assert_eq!(p.code.contains("float Ws[64][36]"), paired);
    }
}

#[test]
fn flat_filter_tensor_product_keeps_fp32_ports_and_one_pixel_tile() {
    use nxrt_ir::DataType;
    for (dtype, bank) in [
        (DataType::Float16, "half"),
        (DataType::BFloat16, "bfloat"),
        (DataType::Float32, "float"),
    ] {
        for (batch, width, sharing, tensor_ops, expected) in [
            (1, 40, true, true, true),
            (2, 64, true, true, true),
            (1, 36, true, true, false),
            (1, 64, false, true, false),
            (1, 64, true, false, false),
        ] {
            let shape = [1, 5, width];
            let p = flat_filter_program(
                true,
                tensor_ops,
                sharing,
                batch,
                32,
                None,
                dtype,
                false,
                ConvInput::Float,
                shape,
                [1, 3, 3],
                shape,
                [1; 3],
                [1; 3],
                [0, 1, 1],
                64,
            );
            if dtype == DataType::Float32 && !expected {
                assert!(p.is_none());
                continue;
            }
            let p = p.unwrap();
            assert!(!p.direct);
            assert_eq!(p.code.contains("mpp::tensor_ops::matmul2d"), expected);
            if expected {
                assert!(p.code.contains("threadgroup float4 X[16][9][8]"));
                assert!(
                    p.code
                        .contains(&format!("using Bank = tensor<device {bank},"))
                );
                let tiles = (5 * (width / 8) + 3) / 4;
                assert_eq!(
                    p.workgroup.unwrap().0,
                    [128 * tiles, batch, if batch * tiles >= 8 { 1 } else { 2 }]
                );
            }
        }
    }
}

#[test]
fn flat_float_filter_shares_input_across_complete_channel_tiles() {
    use nxrt_ir::DataType;
    for (height, oc, tile) in [(63, 128, 64), (64, 128, 128), (64, 192, 64), (64, 256, 128)] {
        let shape = [1, height, 64];
        let p = flat_filter_program(
            true,
            true,
            true,
            1,
            32,
            None,
            DataType::Float32,
            false,
            ConvInput::Float,
            shape,
            [1, 3, 3],
            shape,
            [1; 3],
            [1; 3],
            [0, 1, 1],
            oc,
        )
        .unwrap();
        assert_eq!(p.workgroup.unwrap().0, [128 * height * 2, 1, oc / tile]);
        assert!(p.code.contains("int tile = 0;"));
        assert!(p.code.contains("for (int fy = ch / 16; fy < 3; fy += 2)"));
        assert!(
            p.code
                .contains(&format!("matmul2d_descriptor({tile}, 32, 144,"))
        );
    }
}

#[test]
fn fp32_tensor_convolution_reuses_metal_source_across_extents() {
    use nxrt_ir::DataType;
    let program = |batch, ic, oc, h, w, dtype| {
        let shape = [1, h, w];
        flat_filter_program(
            true,
            true,
            true,
            batch,
            ic,
            Some(DataType::Float32),
            dtype,
            false,
            ConvInput::Float,
            shape,
            [1, 3, 3],
            shape,
            [1; 3],
            [1; 3],
            [0, 1, 1],
            oc,
        )
        .unwrap()
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let first = program(1, 32, 64, 7, 40, dtype);
        let next = program(2, 128, 256, 8, 64, dtype);
        assert_eq!(first.workgroup.unwrap().0, [128 * 9, 1, 1]);
        assert_eq!(next.workgroup.unwrap().0, [128 * 16, 2, 4]);
        assert_eq!(first.code, next.code);
        // FP32 activation staging can hold 128 result rows regardless
        // of filter precision. Keep small grids on 64-channel tiles.
        for (batch, h, tile) in [(3, 21, 64), (4, 16, 128), (3, 22, 128)] {
            let wide = program(batch, 32, 256, h, 64, dtype);
            assert_eq!(wide.workgroup.unwrap().0, [128 * h * 2, batch, 256 / tile]);
            assert!(
                wide.code
                    .contains(&format!("matmul2d_descriptor({tile}, 32, 144,"))
            );
        }
        assert!(first.code.contains("frag_id % image_h : image_h + 1"));
        assert!(first.code.contains("(frag_id / image_h) * 2"));
        // A 32-channel output needs a different matrix descriptor.
        assert_ne!(first.code, program(1, 32, 32, 7, 40, dtype).code);
    }
}

#[test]
fn doubled_fragments_require_direct_tiles() {
    for input in [ConvInput::Doubled, ConvInput::PackedDoubled] {
        let program = |width, tensor_ops| {
            flat_filter_program(
                true,
                tensor_ops,
                true,
                2,
                32,
                None,
                nxrt_ir::DataType::Float16,
                false,
                input,
                [1, 6, width],
                [1, 3, 3],
                [1, 6, width],
                [1; 3],
                [1; 3],
                [0, 1, 1],
                32,
            )
        };
        assert!(program(24, false).is_none());
        assert!(program(20, true).is_none());
        let tile = program(24, true).unwrap();
        assert!(tile.code.contains("v.xxyy"));
        assert_eq!(tile.direct, input == ConvInput::PackedDoubled);
    }
}

#[test]
fn fp32_staging_reads_complete_padded_tiles_only() {
    for (iw, ow, pad, aligned) in [
        (32, 32, 1, true),
        (64, 64, 1, true),
        (65, 65, 1, false),
        (66, 64, 0, false),
        (63, 64, 1, false),
    ] {
        let program = flat_filter_program(
            true,
            true,
            false,
            2,
            35,
            None,
            nxrt_ir::DataType::Float16,
            false,
            ConvInput::Float,
            [1, 5, iw],
            [1, 3, 3],
            [1, 5, ow],
            [1; 3],
            [1; 3],
            [0, 1, pad],
            33,
        )
        .unwrap();
        let (grid, group) = program.workgroup.unwrap();
        assert_eq!(grid, [128, 2, 2 * 5 * ((ow + 31) / 32)]);
        assert_eq!(group, [128, 1, 1]);
        assert_eq!(program.code.contains("int sl = x_tile * 8"), aligned);
        assert_eq!(program.code.contains("int sl = s_first"), !aligned);
        assert!(program.code.contains("simdgroup_float8x8"));
    }
}

// A stride-two tile holds two input planes, at most three filter
// planes and a disjoint output tile. Size for FP32 even with narrow weights.
pub(super) fn stride_tile_fits(stride: i32, local_bytes: u32) -> bool {
    stride != 2 || local_bytes >= 32 * (76 + 3 * 36 + 36) * 4
}

#[test]
fn stride_two_tiles_preserve_fp32_activations_with_narrow_weights() {
    assert!(!stride_tile_fits(2, 28159));
    assert!(stride_tile_fits(2, 28160));
    assert!(stride_tile_fits(1, 16384));
    for (channels, width, tiled) in [(7, 3, false), (8, 3, true), (35, 3, true), (32, 4, false)] {
        let program = flat_filter_program(
            true,
            true,
            false,
            2,
            channels,
            None,
            nxrt_ir::DataType::Float16,
            false,
            ConvInput::Float,
            [1, 5, 69],
            [1, 3, width],
            [1, 3, (71 - width) / 2 + 1],
            [1, 2, 2],
            [1; 3],
            [0, 1, 1],
            33,
        )
        .unwrap();
        assert_eq!(program.workgroup.is_some(), tiled);
        assert_eq!(program.code.contains("simdgroup_float8x8"), tiled);
        assert!(!program.direct);
    }
}

#[test]
fn narrow_mma_requires_matching_activation_precision() {
    for (dtype, fragment) in [
        (nxrt_ir::DataType::Float16, "simdgroup_half8x8"),
        (nxrt_ir::DataType::BFloat16, "simdgroup_bfloat8x8"),
    ] {
        for packed in [true, false] {
            let source = flat_filter_program(
                true,
                true,
                false,
                1,
                32,
                None,
                dtype,
                false,
                if packed {
                    ConvInput::Packed
                } else {
                    ConvInput::Float
                },
                [1, 32, 32],
                [1, 3, 3],
                [1, 32, 32],
                [1, 1, 1],
                [1, 1, 1],
                [0, 1, 1],
                32,
            )
            .unwrap()
            .code;
            assert_eq!(source.contains(fragment), packed);
        }
    }
}

#[test]
fn direct_half_ports_require_complete_input_and_output_vectors() {
    for dtype in [nxrt_ir::DataType::Float16, nxrt_ir::DataType::BFloat16] {
        for (iw, ow, direct) in [(64, 32, true), (63, 32, false), (60, 30, false)] {
            let program = flat_filter_program(
                true,
                true,
                false,
                2,
                8,
                Some(dtype),
                dtype,
                false,
                ConvInput::Packed,
                [1, 8, iw],
                [1, 3, 3],
                [1, 4, ow],
                [1, 2, 2],
                [1; 3],
                [0, 1, 1],
                6,
            )
            .unwrap();
            assert_eq!(program.direct, direct);
            assert_eq!(program.code.contains("args.src.Read"), !direct);
            assert_eq!(program.code.contains("args.output.Write"), !direct);
        }
    }
}

#[test]
fn pointwise_tiles_cover_ragged_planes_and_require_complete_channels() {
    for dtype in [nxrt_ir::DataType::Float16, nxrt_ir::DataType::BFloat16] {
        for (ic, oc, h, w, fast) in [
            (64, 96, 4, 24, true),
            (24, 48, 1, 32, true),
            (12, 48, 1, 32, false),
            (24, 40, 1, 32, false),
            (24, 48, 1, 36, true),
            (24, 48, 1, 7, false),
            (24, 48, 1, 8, true),
            (24, 48, 8, 10, true),
            (24, 48, 3, 11, true),
            (24, 48, 8, 9, true),
            (24, 48, 9, 11, true),
        ] {
            let p = flat_filter_program(
                true,
                true,
                true,
                2,
                ic,
                Some(dtype),
                dtype,
                false,
                ConvInput::Packed,
                [1, h, w],
                [1; 3],
                [1, h, w],
                [1; 3],
                [1; 3],
                [0; 3],
                oc,
            )
            .unwrap();
            assert_eq!(p.code.contains("simdgroup_load(bias_tile"), fast);
            if fast {
                assert!(p.direct);
                let pixels = if h * w % 32 == 16 { 16 } else { 32 };
                if h * w % 8 == 0 {
                    assert!(!p.code.contains("threadgroup "));
                } else {
                    assert!(p.code.contains("edge[64]"));
                }
                assert_eq!(
                    p.workgroup,
                    Some((
                        [32, 2 * ((h * w + pixels - 1) / pixels), oc / 16],
                        [32, 1, 1]
                    ))
                );
            }
        }
    }
}

#[test]
fn tensor_convolution_pads_partial_spatial_tiles_but_requires_complete_channels() {
    for dtype in [nxrt_ir::DataType::Float16, nxrt_ir::DataType::BFloat16] {
        for (batch, ic, oc, h, w, enabled, expected) in [
            (2, 32, 64, 4, 8, true, true),
            (2, 64, 96, 8, 32, true, true),
            (1, 64, 128, 14, 32, true, true),
            (1, 64, 128, 16, 32, true, true),
            (3, 32, 256, 11, 15, true, true),
            (1, 32, 64, 9, 32, true, true),
            (1, 32, 64, 3, 32, true, true),
            (3, 32, 64, 3, 64, true, true),
            (1, 32, 32, 8, 8, true, true),
            (2, 64, 32, 6, 16, true, true),
            (2, 32, 32, 5, 64, true, true),
            (2, 16, 32, 4, 32, true, false),
            (2, 32, 48, 4, 32, true, false),
            (2, 32, 32, 3, 16, true, true),
            (2, 32, 32, 4, 36, true, true),
            (1, 32, 64, 5, 24, true, true),
            (1, 32, 64, 5, 13, true, true),
            (3, 32, 64, 7, 11, true, true),
            (3, 32, 64, 5, 8, true, true),
            (8, 32, 64, 5, 8, true, true),
            (5, 32, 64, 3, 13, true, true),
            (3, 32, 64, 9, 8, true, true),
            (1, 32, 64, 5, 13, false, false),
            (2, 32, 32, 4, 32, false, false),
        ] {
            let shape = [1, h, w];
            for bytes in [22272, 32768] {
                let program = flat_filter_program(
                    true,
                    true,
                    filter_sharing(enabled, bytes),
                    batch,
                    ic,
                    None,
                    dtype,
                    false,
                    ConvInput::Packed,
                    shape,
                    [1, 3, 3],
                    shape,
                    [1; 3],
                    [1; 3],
                    [0, 1, 1],
                    oc,
                )
                .unwrap();
                assert_eq!(program.code.contains("mpp::tensor_ops::matmul2d"), expected);
                if expected {
                    assert!(program.direct);
                    let tiles = batch * ((h * ((w + 7) / 8) + 3) / 4);
                    // The 14-row fixture keeps paired tiles. At 16 rows
                    // the same SRAM can stage a double reduction instead.
                    let wide = matches!((oc, h), (128, 16) | (256, 11));
                    let pixels = if !wide && tiles % 2 == 0 { 64 } else { 32 };
                    let reduction = if wide { 288 } else { 144 };
                    let (tile, rows) = if wide {
                        assert!(program.code.contains("ic0 += 32"));
                        assert!(program.code.contains("int channel = ch % 32;"));
                        ("int tile = 0;", "for (int fy = 0; fy < 3; fy += 1)")
                    } else if pixels == 32 {
                        ("int tile = 0;", "for (int fy = ch / 16; fy < 3; fy += 2)")
                    } else {
                        ("int tile = ch / 16;", "for (int fy = 0; fy < 3; fy += 1)")
                    };
                    assert!(program.code.contains(tile));
                    assert!(program.code.contains(rows));
                    // Each row contributes a whole number of eight-pixel
                    // fragments. Only the last group rounds up across batches.
                    let padded_width = (w + 7) / 8 * 8;
                    let groups = (batch * h * padded_width + pixels - 1) / pixels;
                    let channels = if wide {
                        128
                    } else if oc % 64 == 0 && groups >= 8 {
                        64
                    } else {
                        32
                    };
                    assert!(program.code.contains(&format!(
                        "matmul2d_descriptor({channels}, {pixels}, {reduction},"
                    )));
                    assert!(program.code.contains("bank.slice(ic0 * 9, oc0)"));
                    assert!(!program.code.contains("W[r][fx][lane]"));
                    assert!(
                        program
                            .code
                            .contains(&format!("dextents<int32_t, 2>({pixels}, {reduction})"))
                    );
                    assert!(program.code.contains("oy == 0 ||"));
                    assert!(channels * pixels * 4 <= reduction * pixels * 2);
                    assert!(reduction * pixels * 2 <= 18 * 1024);
                    assert_eq!(
                        program.workgroup,
                        Some(([128, groups, oc / channels], [128, 1, 1]))
                    );
                }
            }
        }
    }
}

#[test]
fn shared_filter_tiles_fit_the_device_and_stay_in_one_plane() {
    assert!(!filter_sharing(false, 32768));
    assert!(!filter_sharing(true, 22271));
    assert!(filter_sharing(true, 22272));
    for (batch, height, width, paired) in [
        (2, 5, 32, true),
        (1, 6, 32, true),
        (1, 5, 64, true),
        (3, 8, 8, true),
        (1, 5, 32, false),
        (2, 4, 36, false),
    ] {
        for enabled in [false, true] {
            let shape = [2, height, width];
            let program = flat_filter_program(
                true,
                true,
                filter_sharing(enabled, 32768),
                batch,
                32,
                None,
                nxrt_ir::DataType::Float16,
                false,
                ConvInput::Packed,
                shape,
                [1, 3, 3],
                shape,
                [1; 3],
                [1; 3],
                [0, 1, 1],
                32,
            )
            .unwrap();
            let (grid, group) = program.workgroup.unwrap();
            let parts = if paired && enabled { 2 } else { 1 };
            let rows = if width == 8 { 4 } else { 1 };
            let tiles = batch * 2 * (height / rows) * ((width + 31) / 32);
            assert_eq!(grid, [128 * parts, tiles / parts, 1]);
            assert_eq!(group, [(128 * parts) as u32, 1, 1]);
        }
    }
}

#[test]
fn small_padded_tiles_share_weights_only_across_complete_rows() {
    for (height, width, expected) in [
        (8, 8, 2),
        (6, 16, 3),
        (5, 16, 5),
        (8, 12, 8),
        (8, 32, 8),
        (5, 64, 10),
    ] {
        for packed in [true, false] {
            let shape = [3, height, width];
            let program = flat_filter_program(
                true,
                true,
                false,
                2,
                32,
                None,
                nxrt_ir::DataType::Float16,
                false,
                if packed {
                    ConvInput::Packed
                } else {
                    ConvInput::Float
                },
                shape,
                [1, 3, 3],
                shape,
                [1; 3],
                [1; 3],
                [0, 1, 1],
                64,
            )
            .unwrap();
            let (grid, _) = program.workgroup.unwrap();
            let expected_grid = if packed {
                [128, 6 * expected, 2]
            } else {
                [128, 2, 6 * height * ((width + 31) / 32)]
            };
            assert_eq!(grid, expected_grid);
            assert_eq!(program.output_shape, [2, 64, 3 * height, width]);
            assert_eq!(
                program.code.contains("int start = sub * 12;"),
                packed && matches!((height, width), (8, 8) | (6, 16) | (_, 32 | 64))
            );
        }
    }
}

#[test]
fn conv3d_window_distinguishes_depth_and_height() {
    let source = flat_filter_program(
        false,
        false,
        false,
        1,
        1,
        None,
        nxrt_ir::DataType::Float16,
        false,
        ConvInput::Float,
        [17, 23, 29],
        [2, 3, 5],
        [7, 7, 7],
        [4, 6, 1],
        [7, 8, 1],
        [9, 10, 0],
        1,
    )
    .unwrap()
    .code;
    assert!(source.contains("od_idx * 4 + fz * 7 - 9"));
    assert!(source.contains("oy * 6 + fy * 8 - 10"));
    assert!(source.contains("iz >= 17"));
    assert!(source.contains("iy >= 23"));
    assert!(source.contains("iz * 23"));
    assert!(source.contains("fz * 3"));
}

fn staged_columns(sw: i32, kw: i32) -> (i32, i32, i32, String, [String; 4]) {
    // Stage each residue class of the horizontal stride contiguously.
    // For tap fx, input offset x * sw + fx lies in plane fx % sw
    // at column x + fx / sw. Each plane spans at most 32 + 7 / sw
    // columns. Include up to three leading lanes in the vector loads.
    let in_row_w = 31 * sw + kw;
    let load_steps = (in_row_w + 3 + 15) / 16;
    let row_stride = if sw == 1 { 44 } else { 76 };
    let staged = |offset: &str| {
        if sw == 1 {
            offset.to_owned()
        } else {
            format!("((({offset}) & 1) * 36 + (({offset}) >> 1))")
        }
    };
    let tap = staged("fx");
    (
        in_row_w,
        load_steps,
        row_stride,
        tap,
        ["p0", "p0 + 1", "p0 + 2", "p0 + 3"].map(staged),
    )
}

fn can_share_fp32_window(kw: i32, ic: i32, ow: i32, oc: i32) -> bool {
    kw == 3 && ic >= 32 && ow >= 32 && oc % 64 == 0
}

fn aligned_stage(part: &str, src_slices: i32, batch: &str) -> String {
    format!(
        r#"
        int sl = x_tile * 8 + sub * 2;
        int offset = sub * 8;
        float4 lo = ch_valid ? args.src.Read(src_row, ic_load, sl, {batch}) : float4(0);
        float4 hi = ch_valid ? args.src.Read(src_row, ic_load, sl+1, {batch}) : float4(0);
        #pragma unroll
        for (int j=0; j<4; ++j) {{
          InRow{part}[ch_local][offset + j + 1] = lo[j];
          InRow{part}[ch_local][offset + j + 5] = hi[j];
        }}
        if (sub == 0) InRow{part}[ch_local][0] = ch_valid && sl > 0 ? args.src.Read(src_row, ic_load, sl-1, {batch}).w : 0.0f;
        if (sub == 3) InRow{part}[ch_local][33] = ch_valid && sl+2 < {src_slices} ? args.src.Read(src_row, ic_load, sl+2, {batch}).x : 0.0f;
"#
    )
}

pub(super) fn float_filter_sharing(has_256_threads: bool, local_bytes: u32) -> bool {
    // Two 32-pixel input tiles with halos, two output tiles and three
    // shared filter planes, all staged as FP32 with a pitch of 36.
    has_256_threads && local_bytes >= (2 + 2 + 3) * 32 * 36 * 4
}

pub(super) fn filter_sharing(has_256_threads: bool, local_bytes: u32) -> bool {
    // The fallback stages two 128-thread tiles and three shared filter planes.
    const TWO_TILES: u32 = 2 * (32 * 48 * 2 + 32 * 36 * 4);
    const FILTER: u32 = 3 * 32 * 36 * 2;
    // The direct kernel needs only 16 * 9 * 64 half elements. Its FP32
    // output reuses this slab after the final reduction barrier.
    has_256_threads && local_bytes >= TWO_TILES + FILTER
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConvInput {
    Float,
    Packed,
    Doubled,
    PackedDoubled,
}

// Geometry shared by planning, private decode and shader generation. The
// direct filter kernel consumes complete channel fragments and no staging
// pass can materialize a partial horizontal fragment for a doubled view.
fn same_window(input: [i32; 2], output: [i32; 2], kernel: [i32; 2], geometry: [i32; 6]) -> bool {
    input == output && kernel == [3, 3] && geometry == [1; 6]
}

fn direct_fragments([ic, oc]: [i32; 2], [oh, ow]: [i32; 2], packed: bool) -> bool {
    ic % 32 == 0
        && oc % 32 == 0
        && (packed
            || (ow % 8 == 0
                && (i64::from(oh) * i64::from(ow) + 31) / 32 <= i64::from(i32::MAX / 128)))
}

pub(crate) fn doubled_geometry(
    node: &nxrt_ir::Node,
    version: u64,
    shapes: &[Vec<usize>],
    output: &[usize],
    packed: bool,
) -> bool {
    let Some(c) = super::Conv2d::new(node, version, shapes) else {
        return false;
    };
    let [_, ic, h, w] = c.inputs[0];
    let [oc, weight_channels, kh, kw] = c.inputs[1];
    let [_, _, oh, ow] = c.output_bhwc;
    let [sh, sw, dh, dw, pt, pl, _, _] = c.geometry;
    c.output == output
        && ic == weight_channels
        && w % 8 == 0
        && h % 2 == 0
        && same_window([h, w], [oh, ow], [kh, kw], [sh, sw, dh, dw, pt, pl])
        && direct_fragments([ic, oc], [oh, ow], packed)
        && (!packed || super::packed_conv(&c, shapes, super::PackedSource::Graph).is_some())
}

pub(crate) fn doubled_storage(packed: bool, has_256_threads: bool, local_bytes: u32) -> bool {
    if packed {
        filter_sharing(has_256_threads, local_bytes)
    } else {
        float_filter_sharing(has_256_threads, local_bytes)
    }
}

#[allow(clippy::too_many_arguments)]
fn flat_filter_program(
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
    pub(super) fn emit(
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

/// Try a flat filter port before expanding FP32 rows for ordinary convolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_emit_flat_conv3d(
    builder: &mut crate::drift::builder::Builder,
    supports_subgroup: bool,
    input: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    bias: Option<(&crate::drift::builder::Value, nxrt_ir::DataType)>,
    weight_dtype: nxrt_ir::DataType,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    oc: i32,
    doubled: bool,
) -> Result<Option<crate::drift::builder::Value>> {
    use crate::drift::builder::{Scalar, Tensor};
    let [batch, ic, _, _] = input.shape();
    let supports_tensor_ops = builder.supports_tensor_ops()?;
    let Some(program) = flat_filter_program(
        supports_subgroup && stride_tile_fits(strides[2], builder.max_workgroup_bytes()?),
        supports_tensor_ops,
        float_filter_sharing(
            builder.supports_x_workgroup(256)?,
            builder.max_workgroup_bytes()?,
        ),
        batch,
        ic,
        bias.map(|(_, dt)| dt),
        weight_dtype,
        weights.half_prefix(),
        if doubled {
            ConvInput::Doubled
        } else {
            ConvInput::Float
        },
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        oc,
    ) else {
        return Ok(None);
    };
    let out_desc = Tensor::new(program.output_shape, Scalar::F32)?;
    emit_graph_program(
        builder,
        &program,
        input,
        weights,
        bias.map(|v| v.0),
        out_desc,
    )
    .map(Some)
}

impl super::Conv3d {
    pub(super) fn half_program(
        &self,
        subgroup: bool,
        tensor_ops: bool,
        sharing: bool,
        bias_dtype: Option<nxrt_ir::DataType>,
        dtype: nxrt_ir::DataType,
        input: ConvInput,
    ) -> Option<Conv3dProgram> {
        flat_filter_program(
            subgroup,
            tensor_ops,
            sharing,
            self.batch,
            self.ic,
            bias_dtype,
            dtype,
            false,
            input,
            self.in_dhw,
            self.k_dhw,
            self.out_dhw,
            self.strides,
            self.dilations,
            self.pads,
            self.oc,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_emit_packed_conv(
    builder: &mut crate::drift::builder::Builder,
    subgroup: bool,
    node: &nxrt_ir::Node,
    version: u64,
    inputs: &[crate::drift::builder::Value],
    shapes: &[Vec<usize>],
    dtype: nxrt_ir::DataType,
    output: &[usize],
    doubled: bool,
) -> Result<Option<crate::drift::builder::Value>> {
    use crate::drift::builder::{Scalar, Tensor};
    let fail = || {
        nxrt_ep_api::EpError::KernelFailed("Drift packed Conv needs matching dense half input, filter, optional bias and output geometry".into())
    };
    let c = super::Conv2d::new(node, version, shapes)
        .and_then(|c| super::packed_conv(&c, shapes, super::PackedSource::Graph))
        .ok_or_else(fail)?;
    if output != c.output
        || inputs.len() != shapes.len()
        || inputs.iter().zip(shapes).enumerate().any(|(i, (v, s))| {
            let lanes = if doubled && i == 0 { 8 } else { 2 };
            v.shape() != [1, 1, 1, s.iter().product::<usize>().div_ceil(lanes) as i32]
        })
    {
        return Err(fail());
    }
    let Some(program) = c.half_program(
        subgroup,
        builder.supports_tensor_ops()?,
        filter_sharing(
            builder.supports_x_workgroup(256)?,
            builder.max_workgroup_bytes()?,
        ),
        c.has_bias.then_some(dtype),
        dtype,
        if doubled {
            ConvInput::PackedDoubled
        } else {
            ConvInput::Packed
        },
    ) else {
        return Ok(None);
    };
    let count = output.iter().product::<usize>();
    let target = Tensor::new([1, 1, 1, (count / 2) as i32], Scalar::I32)?;
    let [input, weights, rest @ ..] = inputs else {
        return Err(fail());
    };
    if program.direct {
        return emit_graph_program(builder, &program, input, weights, rest.first(), target)
            .map(Some);
    }
    // Partial vectors and devices without native half MMA retain the same
    // FP32 staging boundaries as the standalone packed convolution.
    let src = Tensor::new([c.batch, c.ic, c.in_dhw[1], c.in_dhw[2]], Scalar::F32)?;
    let x = crate::cast::emit_graph_packed_float(
        builder,
        input,
        dtype,
        src,
        shapes[0].iter().product(),
        true,
    )?;
    let y = emit_graph_program(
        builder,
        &program,
        &x,
        weights,
        rest.first(),
        Tensor::new(program.output_shape, Scalar::F32)?,
    )?;
    crate::cast::emit_graph_packed_float(builder, &y, dtype, target, count, false).map(Some)
}

fn emit_graph_program(
    builder: &mut crate::drift::builder::Builder,
    program: &Conv3dProgram,
    input: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    bias: Option<&crate::drift::builder::Value>,
    out_desc: crate::drift::builder::Tensor,
) -> Result<crate::drift::builder::Value> {
    let (grid, group) = match program.workgroup {
        Some((g, wg)) => (Some([g[0] as u32, g[1] as u32, g[2] as u32]), Some(wg)),
        None => (None, None),
    };
    let mut sh_ins: Vec<(&std::ffi::CStr, &crate::drift::builder::Value)> =
        vec![(c"src", input), (c"weights", weights)];
    if let Some(b) = bias {
        sh_ins.push((c"bias", b));
    }
    // SAFETY: Both callers validate dense logical extents and packed filter
    // and bias spans. Direct pointwise kernels guard the spatial tail,
    // direct 3x3 kernels guard row tails and other direct programs consume
    // complete vectors in flat words.
    // Staged programs use the matching FP32 shapes.
    let res = unsafe {
        builder.shader(
            &program.code,
            &sh_ins,
            &[(c"output", out_desc)],
            grid,
            group,
        )
    }?;
    Ok(res[0].clone())
}

fn filter_planes(kw: i32, row_stride: i32, max_workgroup_bytes: u32) -> i32 {
    let bytes = 32 * (row_stride + kw * 36) * 4;
    if kw <= 4 && bytes as u32 <= max_workgroup_bytes {
        kw
    } else {
        1
    }
}

// A 32-wide tile reads 31 + span values. Keep the row pitch at
// four modulo eight for the SIMD-group loads.
fn dilated_row_stride(span: i32) -> i32 {
    ((31 + span + 3) / 8) * 8 + 4
}

#[allow(clippy::too_many_arguments)]
fn build_conv3d_fp32_program(
    supports_subgroup: bool,
    has_256_threads: bool,
    max_workgroup_bytes: u32,
    batch: i32,
    ic: i32,
    oc: i32,
    ic_g: i32,
    has_bias: bool,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
    channels_last: bool,
) -> Conv3dProgram {
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [dd, dh, dw] = dilations;
    let [pd, pt, pl] = pads;
    let oc_g = oc / groups;
    let output_shape = [batch, oc, od * oh, ow];

    let boundary_weight = if channels_last {
        "args.weights.Read(fx,fy,channel/4,out_oc)[channel%4]".to_owned()
    } else {
        format!("args.weights.Read(fz*{kh}+fy,channel,fx/4,out_oc)[fx%4]")
    };
    let scalar_weight = if channels_last {
        "args.weights.Read(fx,w_row,local/4,c)[local%4]"
    } else {
        "args.weights.Read(w_row, local, fx / 4, c)[fx % 4]"
    };

    // For three adjacent taps, one 32-channel input window and six
    // 32-channel filter planes fit in the same seven FP32 tiles as
    // paired-batch filter sharing. Each SIMD group still owns eight outputs.
    // Dilation changes the staged input span, not the number of filter
    // planes. Bound both the source window and threadgroup allocation.
    let span = (kw - 1).checked_mul(dw).and_then(|v| v.checked_add(1));
    let wide = sw == 1
        && dw == 1
        && can_share_fp32_window(kw, ic, ow, oc)
        && float_filter_sharing(has_256_threads, max_workgroup_bytes);
    let tile = if wide { 64 } else { 32 };
    // Tiled Apple Silicon `simdgroup_float8x8` implicit-GEMM 3D convolution
    // with masked loads for partial tiles and horizontal padding. Each batch
    // owns a disjoint range of Z groups and reuses the same weights and bias.
    // Stride two needs two input planes. Only pay for that staging when
    // there is at least one full reduction fragment per tap.
    if supports_subgroup
        && batch > 0
        && groups == 1
        && (sw == 1 || (sw == 2 && ic >= 8))
        && (1..=8).contains(&kw)
        && let Some(span @ 1..=64) = span
        && (dw == 1
            || (sw == 1
                && dw > 1
                && max_workgroup_bytes >= 32 * (dilated_row_stride(span) + 36) as u32 * 4))
        && (0..=i32::MAX - 48).contains(&pl)
        && ow <= (i32::MAX - 96) / sw
        && iw <= i32::MAX - 3
        && oc >= 8
        && ow >= 4
        && let Some(x_tiles) = ow.checked_add(31).map(|v| v / 32)
        && let Some(y_groups) = od.checked_mul(oh).and_then(|v| v.checked_mul(x_tiles))
        && let Some(channel_tiles) = oc.checked_add(tile - 1).map(|v| v / tile)
        && let Some(z_groups) = channel_tiles.checked_mul(batch)
    {
        let (in_row_w, load_steps, row_stride, tap, [lane0, lane1, lane2, lane3]) =
            staged_columns(sw, span);
        let (row_stride, tap) = if dw == 1 {
            (row_stride, tap)
        } else {
            (dilated_row_stride(span), format!("fx * {dw}"))
        };
        let row_stride = if wide { 36 } else { row_stride };
        let src_slices = (iw + 3) / 4;
        let bias_epilogue = if has_bias {
            "args.bias.Read(0, out_oc, 0, 0).x"
        } else {
            "0.0f"
        };
        // Zero-filled taps are neutral for finite weights. If a skipped tap
        // held NaN/Inf, recompute only the affected boundary result without it.
        // Test exponent bits so fast-math cannot elide the nonfinite check.
        let repair = if pl == 0 && (ow - 1) * sw + span <= iw {
            String::new()
        } else {
            format!(
                r#"
    for(int j=0;j<8;++j) {{
      int ox=ox0+p0+j;
      if(ox>={ow} || (ox*{sw}>={pl} && ox*{sw}-{pl}+{span} <= {iw})) continue;
      if((as_type<uint>(Ws[ch_local][p0+j]) & 0x7f800000u)!=0x7f800000u) continue;
      float sum=0.0f;
      for(int fz=0;fz<{kd};++fz) {{
        int iz=od_idx*{sd}+fz*{dd}-{pd};
        if(iz<0 || iz>={id}) continue;
        for(int fy=0;fy<{kh};++fy) {{
          int iy=oy*{sh}+fy*{dh}-{pt};
          if(iy<0 || iy>={ih}) continue;
          for(int channel=0;channel<{ic};++channel) {{
            for(int fx=0;fx<{kw};++fx) {{
              int ix=ox*{sw}-{pl}+fx*{dw};
              if(ix<0 || ix>={iw}) continue;
              sum+=args.src.Read(iz*{ih}+iy,channel,ix/4,batch_index)[ix%4]
                  *{boundary_weight};
            }}
          }}
        }}
      }}
      Ws[ch_local][p0+j]=sum;
    }}
"#
            )
        };
        // A filter row fitting one float4 can share its load and both
        // barriers across all taps. Keep a single plane for wider filters
        // and devices without enough reported threadgroup storage.
        let planes = filter_planes(kw, row_stride, max_workgroup_bytes);
        let filter_rows = tile * planes;
        // OHWI stores adjacent input channels together. Stage both
        // layouts into the same workgroup tile without an intermediate.
        let load_weights = if channels_last {
            format!(
                r#"
          for (int f = 0; f < {planes}; ++f) {{
            for (int j = 0; j < 8; j += 4) {{
              int channel = ic0 + k_base + j;
              float4 v = (oc_valid && channel < {ic} && base+f < {kw})
                  ? args.weights.Read(base+f,w_row,channel/4,oc_idx)
                  : float4(0.0f);
              for (int l=0; l<4; ++l)
                Ws[{tile}*f+ch_local][k_base+j+l] = channel+l < {ic} ? v[l] : 0.0f;
            }}
          }}"#
            )
        } else {
            format!(
                r#"
          #pragma unroll
          for (int j = 0; j < 8; ++j) {{
            int ic_w = ic0 + k_base + j;
            float4 v = (oc_valid && ic_w < {ic})
                ? args.weights.Read(w_row, ic_w, base/4, oc_idx)
                : float4(0.0f);
            #pragma unroll
            for (int f = 0; f < {planes}; ++f) {{
              Ws[{tile} * f + ch_local][k_base + j] = v[(base + f) & 3];
            }}
          }}
"#
            )
        };
        let stage = if sw == 1 && dw == 1 && kw == 3 && pl == 1 && iw == ow && ow % 32 == 0 {
            aligned_stage("", src_slices, "batch_index")
        } else {
            format!(
                r#"
        #pragma unroll
          for (int s_step = 0; s_step < {load_steps}; ++s_step) {{
            int sl = s_first + sub + s_step * 4;
            float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
                ? args.src.Read(src_row, ic_load, sl, batch_index)
                : float4(0.0f);
            int ix0 = sl * 4;
            int p0 = ix0 - ix_start;
            if (p0 >= 0 && p0 < {in_row_w}) InRow[ch_local][{lane0}] = (ix0 >= 0 && ix0 < {iw}) ? v.x : 0.0f;
            if (p0 + 1 >= 0 && p0 + 1 < {in_row_w}) InRow[ch_local][{lane1}] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? v.y : 0.0f;
            if (p0 + 2 >= 0 && p0 + 2 < {in_row_w}) InRow[ch_local][{lane2}] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? v.z : 0.0f;
            if (p0 + 3 >= 0 && p0 + 3 < {in_row_w}) InRow[ch_local][{lane3}] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? v.w : 0.0f;
          }}
"#
            )
        };
        let code = shader_template!(
            tile, x_tiles, channel_tiles, oh, sw, pl, row_stride, filter_rows, oc, kd, sd, dd, pd,
            id, ih, kh, sh, dh, pt, ic, stage, kw, planes, load_weights, tap, bias_epilogue, repair;
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int group_y = ucl::GetGroupId<1>();
  int y = group_y / {x_tiles};
  int x_tile = group_y % {x_tiles};
  int ox0 = x_tile * 32;
  int group_z = ucl::GetGroupId<2>();
  int batch_index = group_z / {channel_tiles};
  int oc0 = (group_z % {channel_tiles}) * {tile};
  int od_idx = y / {oh};
  int oy = y % {oh};
  int ix_start = ox0 * {sw} - {pl};
  int s_first = ix_start >= 0 ? (ix_start >> 2) : -(((-ix_start) + 3) >> 2);

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][{row_stride}];
  threadgroup float Ws[{filter_rows}][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};
  int k_base = sub * 8;

"#,
            conv3d_window!(""),
            r#"
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        if (ch_local < 32) {{
          int ic_load = ic0 + ch_local;
          bool ch_valid = ic_load < {ic};
{stage}
        }}
        for (int base = 0; base < {kw}; base += {planes}) {{
{load_weights}
          ucl::SyncThreads<WorkGroup, Local>();
          #pragma unroll
          for (int f = 0; f < {planes}; ++f) {{
            int fx = base + f;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {{
              simdgroup_float8x8 w_mat, x0, x1, x2, x3;
              simdgroup_load(w_mat, &Ws[{tile} * f + sg * 8][kk], 36);
              simdgroup_load(x0, &InRow[kk][{tap} + 0], {row_stride});
              simdgroup_load(x1, &InRow[kk][{tap} + 8], {row_stride});
              simdgroup_load(x2, &InRow[kk][{tap} + 16], {row_stride});
              simdgroup_load(x3, &InRow[kk][{tap} + 24], {row_stride});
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
{repair}
    if (s0 < args.output.Slices()) {{
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;
      args.output.Write(v0, y, out_oc, s0, batch_index);
    }}
    if (s0 + 1 < args.output.Slices()) {{
      float4 v1 = float4(Ws[ch_local][p0 + 4], Ws[ch_local][p0 + 5], Ws[ch_local][p0 + 6], Ws[ch_local][p0 + 7]) + b_val;
      args.output.Write(v1, y, out_oc, s0 + 1, batch_index);
    }}
  }}
}}
"#
        );
        return Conv3dProgram {
            direct: false,
            code,
            output_shape,
            workgroup: Some(([tile * 4, y_groups, z_groups], [tile as u32 * 4, 1, 1])),
        };
    }

    let bias_init = if has_bias {
        "args.bias.Read(0, c, 0, 0).x"
    } else {
        "0.0f"
    };
    let code = if !channels_last && sw == 1 && dw == 1 && kw <= 9 && pl >= 0 {
        let (left_pad_slices, mask_decls, tap_body) =
            emit_contiguous_width_taps(iw, kw, pl, "src_row", "w_row", "c");
        shader_template!(
            START, oh, oc_g, bias_init, left_pad_slices, mask_decls, ic_g, kd, sd, dd, pd, id,
            ih, kh, sh, dh, pt, tap_body;
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  int group = c / {oc_g};
  result = ucl::Init<float4>({bias_init});
  int base_slice = slice - {left_pad_slices};
{mask_decls}  for (int local = 0; local < {ic_g}; ++local) {{
    int channel = group * {ic_g} + local;
"#,
            conv3d_window!("  "),
            r#"
{tap_body}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else {
        // Weight-hoisted general 3D Conv: read each weight once across all 4 output lanes.
        shader_template!(
            START, oh, oc_g, bias_init, ic_g, kd, sd, dd, pd, id, ih, kh, sh, dh, pt, kw,
            scalar_weight, ow, sw, dw, pl, iw;
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  int group = c / {oc_g};
  result = ucl::Init<float4>({bias_init});
  for (int local = 0; local < {ic_g}; ++local) {{
    int channel = group * {ic_g} + local;
"#,
            conv3d_window!("  "),
            r#"
        for (int fx = 0; fx < {kw}; ++fx) {{
          float weight = {scalar_weight};
          for (int lane = 0; lane < 4; ++lane) {{
            int ox = 4 * slice + lane;
            if (ox >= {ow}) continue;
            int ix = ox * {sw} + fx * {dw} - {pl};
            if (ix < 0 || ix >= {iw}) continue;
            float source_value = args.src.Read(src_row, channel, ix / 4, b)[ix % 4];
            result[lane] += source_value * weight;
          }}
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    };
    Conv3dProgram {
        direct: false,
        code,
        output_shape,
        workgroup: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn convolution_3d(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    bias: Option<Value>,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
) -> Result<Value> {
    let [batch, ic, _, _] = input.shape();
    let [oc, ic_g, _, _] = weights.shape();
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];

    if batch == 1
        && groups == 1
        && kd == 1
        && kh == 1
        && kw == 1
        && sd == 1
        && sh == 1
        && sw == 1
        && pd == 0
        && pt == 0
        && pl == 0
        && id == od
        && ih == oh
        && iw == ow
        && let Some(spatial) = id.checked_mul(ih).and_then(|dh| dh.checked_mul(iw))
    {
        let w_mat = builder.reshape(weights, [1, 1, oc, ic])?;
        let x_mat = builder.reshape(input, [1, 1, ic, spatial])?;
        let y_mat = builder.batched_matmul(w_mat, x_mat, [1, 1, oc, spatial])?;
        let y = builder.reshape(y_mat, output_shape)?;
        return if let Some(bias) = bias {
            builder.elementwise(ElementwiseOperation::Add, y, bias, output_shape)
        } else {
            Ok(y)
        };
    }

    let program = build_conv3d_fp32_program(
        builder.supports_subgroup(),
        builder.max_workgroup_x() >= 256,
        builder.max_workgroup_bytes(),
        batch,
        ic,
        oc,
        ic_g,
        bias.is_some(),
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        groups,
        false,
    );
    match (program.workgroup, bias) {
        (Some((grid, group)), Some(bias)) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights), (c"bias", bias)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (Some((grid, group)), None) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (None, Some(bias)) => builder.named_shader(
            [(c"src", input), (c"weights", weights), (c"bias", bias)],
            program.output_shape,
            &program.code,
        ),
        (None, None) => builder.named_shader(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            &program.code,
        ),
    }
}

/// Whole-graph entry point sharing the exact same verified FP32 3D convolution
/// shader (`1x1x1` GEMM / `simdgroup_float8x8` / contiguous tap / general).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_conv3d(
    builder: &mut crate::drift::builder::Builder,
    supports_subgroup: bool,
    input: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    bias: Option<&crate::drift::builder::Value>,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
    channels_last: bool,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Binary, Scalar, Tensor};
    let [batch, ic, _, _] = input.shape();
    let [oc, second, _, last] = weights.shape();
    let ic_g = if channels_last { last } else { second };
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];

    if batch == 1
        && groups == 1
        && kd == 1
        && kh == 1
        && kw == 1
        && sd == 1
        && sh == 1
        && sw == 1
        && pd == 0
        && pt == 0
        && pl == 0
        && id == od
        && ih == oh
        && iw == ow
        && let Some(spatial) = id.checked_mul(ih).and_then(|dh| dh.checked_mul(iw))
    {
        let w_mat = builder.reshape(weights, [1, 1, oc, ic])?;
        let x_mat = builder.reshape(input, [1, 1, ic, spatial])?;
        let y_mat = builder.matmul(&w_mat, &x_mat)?;
        let y = builder.reshape(&y_mat, output_shape)?;
        return if let Some(bias) = bias {
            builder.binary(Binary::Add, &y, bias)
        } else {
            Ok(y)
        };
    }

    let program = build_conv3d_fp32_program(
        supports_subgroup,
        builder.supports_x_workgroup(256)?,
        builder.max_workgroup_bytes()?,
        batch,
        ic,
        oc,
        ic_g,
        bias.is_some(),
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        groups,
        channels_last,
    );
    let out_desc = Tensor::new(program.output_shape, Scalar::F32)?;
    let (grid, group) = match program.workgroup {
        Some((g, wg)) => (Some([g[0] as u32, g[1] as u32, g[2] as u32]), Some(wg)),
        None => (None, None),
    };
    let mut sh_ins: Vec<(&std::ffi::CStr, &crate::drift::builder::Value)> =
        vec![(c"src", input), (c"weights", weights)];
    if let Some(b) = bias {
        sh_ins.push((c"bias", b));
    }
    // SAFETY: coordinates are validated against exact `[batch, ic, id*ih, iw]`,
    // filters in OI(DH)W or OHWI layout, and `[batch, oc, od*oh, ow]` extents.
    let res = unsafe {
        builder.shader(
            &program.code,
            &sh_ins,
            &[(c"output", out_desc)],
            grid,
            group,
        )
    }?;
    Ok(res[0].clone())
}

pub(super) fn pool(
    builder: &mut Builder<'_>,
    input: Value,
    output: [i32; 4],
    geometry: [i32; 8],
    opcode: u32,
) -> Result<Value> {
    builder.named_shader([(c"src", input)], output, &pool_source(geometry, opcode))
}

pub(crate) fn pool_source([kh, kw, sh, sw, pt, pl, power, _]: [i32; 8], opcode: u32) -> String {
    let max_pool = opcode == 43;
    let (accumulation, finish) = match (opcode, power) {
        (43, _) => ("sum = max(sum, value);".to_owned(), String::new()),
        (44, _) => (
            "sum += value;".to_owned(),
            "sum = count == 0 ? ucl::Reinterpret<uint, float>(0x7fc00000u) : sum / ucl::Convert<float>(count);".into(),
        ),
        (45, _) => (
            "sum += value;".to_owned(),
            format!("sum /= ucl::Convert<float>({kh}) * ucl::Convert<float>({kw});"),
        ),
        (70, 1) => ("sum += fabs(value);".to_owned(), String::new()),
        (70, 2) => (
            "sum += value * value;".to_owned(),
            "sum = sqrt(sum);".into(),
        ),
        _ => (
            format!("if (value != 0.0f) sum += pow(fabs(value), ucl::Convert<float>({power}));"),
            format!("if (sum != 0.0f) sum = pow(sum, 1.0f / ucl::Convert<float>({power}));"),
        ),
    };
    let init = if max_pool {
        "ucl::Reinterpret<uint, float>(0xff800000u)"
    } else {
        "0.0f"
    };
    format!(
        r#"{START}
  int top = y * {sh} - {pt};
  for (int lane = 0; lane < 4; ++lane) {{
    int x = slice * 4 + lane;
    if (x >= args.output.Channels()) continue;
    int left = x * {sw} - {pl};
    float sum = {init};
    int count = 0;
    for (int h = max(0, top); h < min(args.src.Width(), top + {kh}); ++h) {{
      for (int w = max(0, left); w < min(args.src.Channels(), left + {kw}); ++w) {{
        float value = args.src.Read(h, c, w / 4, b)[w % 4];
        {accumulation}
        count += 1;
      }}
    }}
    {finish}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
    )
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int y = linear / args.output.Batch();
  int c = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (y >= args.output.Width() || c >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_staging_respects_vector_and_device_bounds() {
        for stride in [44, 76] {
            for kw in 2..=4 {
                let bytes = (32 * (stride + 36 * kw) * 4) as u32;
                assert_eq!(filter_planes(kw, stride, bytes), kw);
                assert_eq!(filter_planes(kw, stride, bytes - 1), 1);
                assert_eq!(filter_planes(kw, stride, 0), 1);
            }
            assert_eq!(filter_planes(5, stride, u32::MAX), 1);
        }
    }

    #[test]
    fn fp32_window_sharing_requires_full_tiles_and_device_capacity() {
        let grid = |threads, bytes, oc| {
            build_conv3d_fp32_program(
                true,
                threads,
                bytes,
                2,
                33,
                oc,
                33,
                false,
                [1, 2, 35],
                [1, 1, 3],
                [1, 2, 35],
                [1; 3],
                [1; 3],
                [0, 0, 1],
                1,
                false,
            )
            .workgroup
        };
        let bytes = 7 * 32 * 36 * 4;
        assert_eq!(grid(true, bytes, 128), Some(([256, 4, 4], [256, 1, 1])));
        let small = Some(([128, 4, 8], [128, 1, 1]));
        assert_eq!(grid(false, bytes, 128), small);
        assert_eq!(grid(true, bytes - 1, 128), small);
        assert_eq!(grid(true, bytes, 127), small);
    }

    #[test]
    fn tiled_convolution_bounds_filter_span_and_supported_stride() {
        let program = |subgroup, channels, stride, dilation| {
            build_conv3d_fp32_program(
                subgroup,
                true,
                32768,
                1,
                channels,
                9,
                channels,
                false,
                [1, 2, 69],
                [1, 1, 7],
                [1, 2, (69 - 6 * (dilation - 1) - 1) / stride + 1],
                [1, 1, stride],
                [1, 1, dilation],
                [0, 0, 3],
                1,
                false,
            )
        };
        assert_eq!(
            program(true, 8, 2, 1).workgroup,
            Some(([128, 4, 1], [128, 1, 1]))
        );
        assert!(program(true, 3, 1, 1).workgroup.is_some());
        assert!(program(true, 7, 2, 1).workgroup.is_none());
        assert!(program(false, 8, 2, 1).workgroup.is_none());
        assert!(program(true, 8, 3, 1).workgroup.is_none());
        assert!(program(true, 8, 2, 2).workgroup.is_none());
        assert!(program(true, 8, 1, 3).workgroup.is_some());
        assert!(program(true, 8, 1, 9).workgroup.is_some());
        assert!(program(true, 8, 1, 11).workgroup.is_none());
        for span in 1..=64 {
            let pitch = dilated_row_stride(span);
            assert!((31 + span..31 + span + 8).contains(&pitch));
            assert_eq!(pitch % 8, 4);
        }
    }
}
