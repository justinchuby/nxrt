use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn build_conv3d_fp32_program(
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
pub(in super::super) fn convolution_3d(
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

pub(in super::super) fn pool(
    builder: &mut Builder<'_>,
    input: Value,
    output: [i32; 4],
    geometry: [i32; 8],
    opcode: u32,
) -> Result<Value> {
    builder.named_shader([(c"src", input)], output, &pool_source(geometry, opcode))
}
