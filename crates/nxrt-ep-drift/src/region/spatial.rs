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

mod flat_filter;
use flat_filter::*;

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

mod volume;
pub(crate) use volume::*;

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
mod tests;
