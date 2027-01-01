use super::*;

pub(super) fn emit_graph_conv1d_bias(
    builder: &mut Builder,
    y: &Value,
    bias: &Value,
    batch: usize,
    oc: usize,
    ow: usize,
) -> Result<Value> {
    let b_flat = builder.reshape(bias, [1, 1, 1, oc as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float4 v = args.src.Read(c, b, s, 0);
  float bv = args.bias.Read(0, 0, c / 4, 0)[c % 4];
  float4 biased = v + ucl::Init<float4>(bv);
  args.output.Write(biased, c, b, s, 0);
}}
"#
    );
    // SAFETY: coordinates are bounds-checked against exact `[1, batch, oc, ow]` and `[1, 1, 1, oc]` extents.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", y), (c"bias", &b_flat)],
            &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
            Some([slices, oc as u32, batch as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

pub(super) const TEMPORAL_PATCH_ELEMENTS: usize = 16_000_000;

pub(in super::super) const MAX_IM2COL_WIDTH: usize = TEMPORAL_PATCH_ELEMENTS / 64;

// Bound each intermediate to the same budget as the full projection. Avoid
// expanding a single direct dispatch into an unbounded number of graph nodes.
pub(super) fn temporal_patch_limit(ic: usize, oc: usize, taps: usize, width: usize) -> Option<i32> {
    let limit = TEMPORAL_PATCH_ELEMENTS
        .checked_div(width)?
        .checked_div(taps)?;
    (ic >= 64 && limit > 0 && oc.div_ceil(limit) <= 64).then_some(limit as i32)
}

pub(in super::super) fn transpose_columns_fit(columns: usize, width: usize) -> bool {
    columns
        .checked_mul(width)
        .is_some_and(|n| n <= TEMPORAL_PATCH_ELEMENTS)
}

pub(super) fn emit_graph_conv1d_or_transpose(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let transposed = node.op_type == "ConvTranspose";
    let (x, w, bias) = match inputs {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(b)),
        _ => return Err(unsupported(node, "Conv1d expects 2 or 3 inputs")),
    };
    let x_shape = logical_shape(graph, node.inputs()[0].unwrap())?;
    let w_shape = logical_shape(graph, node.inputs()[1].unwrap())?;
    let y_shape = logical_shape(graph, output)?;
    let ([batch, ic, iw], [w0, w1, kw], [out_b, oc, ow]) =
        (x_shape.as_slice(), w_shape.as_slice(), y_shape.as_slice())
    else {
        return Err(unsupported(node, "Conv1d expects rank-3 tensors"));
    };
    let (&batch, &ic, &iw, &w0, &w1, &kw, &out_b, &oc, &ow) =
        (batch, ic, iw, w0, w1, kw, out_b, oc, ow);
    if batch == 0 || out_b != batch || ic == 0 || oc == 0 || kw == 0 || iw == 0 || ow == 0 {
        return Err(unsupported(node, "Conv1d expects nonempty dimensions"));
    }
    let groups = usize::try_from(node.attr("group").and_then(|a| a.as_int()).unwrap_or(1))
        .ok()
        .filter(|&g| g > 0 && ic.is_multiple_of(g) && oc.is_multiple_of(g))
        .ok_or_else(|| unsupported(node, "Conv1d groups must divide both channel counts"))?;
    let inputs_per_group = ic / groups;

    if transposed {
        if groups != 1 || w0 != ic || w1 != oc {
            return Err(unsupported(node, "ConvTranspose1d weight shape mismatch"));
        }
    } else if w0 != oc || w1 != inputs_per_group {
        return Err(unsupported(node, "Conv1d weight shape mismatch"));
    }
    let sw = node
        .attr("strides")
        .and_then(|a| a.as_ints())
        .and_then(|s| s.first().copied())
        .unwrap_or(1) as i32;
    let dw = node
        .attr("dilations")
        .and_then(|a| a.as_ints())
        .and_then(|d| d.first().copied())
        .unwrap_or(1) as i32;
    let pl = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.first().copied())
        .unwrap_or(0) as i32;
    let pr = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.get(1).copied())
        .unwrap_or(pl as i64) as i32;
    if sw <= 0 || dw <= 0 || pl < 0 || pr < 0 {
        return Err(unsupported(node, "Conv1d invalid stride/dilation/pad"));
    }

    let x_4d = builder.reshape(x, [1, batch as i32, ic as i32, iw as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;

    if transposed {
        if batch == 1
            && dw == 1
            && let Some(oc_kw) = oc.checked_mul(kw)
            && transpose_columns_fit(oc_kw, iw)
        {
            // Fast GEMM + col2im path (covers all Oobleck/HiFi-GAN upsample layers).
            let w_flat = builder.reshape(w, [1, 1, ic as i32, oc_kw as i32])?;
            let w_t = builder.transpose(&w_flat, [0, 1, 3, 2])?;
            let col = builder.matmul(&w_t, &x_4d)?;
            let bias_expr = if bias.is_some() {
                "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
            } else {
                "0.0f"
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || c >= {oc}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix = (x_pad - kx0) / {sw};
    float sum = b_val;
    int row_base = c * {kw};
    for (int kx = kx0; kx < {kw}; kx += {sw}) {{
      if (ix < 0) break;
      if (ix < {iw}) {{
        sum += args.col.Read(row_base + kx, 0, ix / 4, 0)[ix % 4];
      }}
      ix -= 1;
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, 0, s, 0);
}}
"#
            );
            let b_flat = bias
                .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
                .transpose()?;
            let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"col", &col)];
            if let Some(bf) = b_flat.as_ref() {
                sh_ins.push((c"bias", bf));
            }
            // SAFETY: all coordinates are checked against `[1, 1, oc*kw, iw]` and `[1, 1, oc, ow]`.
            let res = unsafe {
                builder.shader(
                    &shader,
                    &sh_ins,
                    &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                    Some([slices, oc as u32, 1]),
                    None,
                )
            }?;
            return Ok(res[0].clone());
        }
        if batch == 1
            && dw == 1
            && subgroup
            && let Some(result) =
                overlap::project(builder, &x_4d, w, bias, [ic, iw, oc, ow, kw], [sw, pl, pr])?
        {
            return Ok(result);
        }
        // For long signals reuse the batched patch path. Each tile owns
        // whole output channels, so overlap only needs a local reduction.
        if batch == 1
            && dw == 1
            && let Some(limit) = temporal_patch_limit(ic, oc, kw, iw)
        {
            return emit_transpose_patches(graph, builder, node, inputs, output, false, limit);
        }
        // General direct 1D ConvTranspose fallback.
        let w_4d = builder.reshape(w, [1, ic as i32, oc as i32, kw as i32])?;
        let bias_expr = if bias.is_some() {
            "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
        } else {
            "0.0f"
        };
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix0 = (x_pad - kx0) / {sw};
    float sum = b_val;
    for (int ic_i = 0; ic_i < {ic}; ++ic_i) {{
      int ix = ix0;
      for (int kx = kx0; kx < {kw}; kx += {sw}) {{
        if (ix < 0) break;
        if (ix < {iw}) {{
          float xv = args.src.Read(ic_i, b, ix / 4, 0)[ix % 4];
          float wv = args.weights.Read(c, ic_i, kx / 4, 0)[kx % 4];
          sum += xv * wv;
        }}
        ix -= 1;
      }}
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, b, s, 0);
}}
"#
        );
        let b_flat = bias
            .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
            .transpose()?;
        let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"src", &x_4d), (c"weights", &w_4d)];
        if let Some(bf) = b_flat.as_ref() {
            sh_ins.push((c"bias", bf));
        }
        // SAFETY: coordinates are checked against `[1, batch, ic, iw]`, `[1, ic, oc, kw]`, `[1, batch, oc, ow]`.
        let res = unsafe {
            builder.shader(
                &shader,
                &sh_ins,
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some([slices, oc as u32, batch as u32]),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }

    // Non-transposed 1D Conv:
    // Case 1: Pointwise kw==1, sw==1, pads==0 -> direct GPU GEMM.
    if groups == 1 && batch == 1 && kw == 1 && sw == 1 && pl == 0 && pr == 0 && iw == ow {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic as i32])?;
        let y = builder.matmul(&w_mat, &x_4d)?;
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Case 2: im2col + GPU GEMM (fast tiled Metal matmul). Only materialize zero-padded
    // im2col entries when there are no padded taps OR weights are constant finite initializers
    // (preserving IEEE-754 `0 * Inf` semantics for runtime weights with padded borders).
    let last_tap = (ow as i64 - 1)
        .checked_mul(sw as i64)
        .and_then(|a| a.checked_add((kw as i64 - 1).checked_mul(dw as i64)?));
    let no_pad_taps = pl == 0 && last_tap.is_some_and(|t| t < iw as i64);
    let weights_finite_const = node
        .inputs()
        .get(1)
        .copied()
        .flatten()
        .filter(|&id| graph.is_constant_initializer(id))
        .and_then(|id| graph.initializers().get(&id))
        .is_some_and(|wref| match wref {
            WeightRef::Inline(td) if td.dtype == DataType::Float32 => td
                .data
                .chunks_exact(4)
                .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
            _ => false,
        });
    if groups == 1
        && batch == 1
        && (no_pad_taps || weights_finite_const)
        && let Some(ic_kw) = ic.checked_mul(kw)
        && ic_kw > 0
        && ic_kw <= MAX_IM2COL_WIDTH
    {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic_kw as i32])?;
        let emit_im2col_chunk = |builder: &mut Builder,
                                 x_4d: &Value,
                                 start_ox: usize,
                                 chunk_w: usize|
         -> Result<Value> {
            let col_shape = [1, 1, ic_kw as i32, chunk_w as i32];
            let chunk_slices = chunk_w.div_ceil(4) as u32;
            let im2col_shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || row >= {ic_kw}) return;
  int ic_i = row / {kw};
  int fx = row % {kw};
  int tap_off = fx * {dw} - {pl};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int local_ox = s * 4 + lane;
    if (local_ox >= {chunk_w}) continue;
    int ox = {start_ox} + local_ox;
    int ix = ox * {sw} + tap_off;
    if (ix >= 0 && ix < {iw}) {{
      res[lane] = args.src.Read(ic_i, 0, ix / 4, 0)[ix % 4];
    }}
  }}
  args.output.Write(res, row, 0, s, 0);
}}
"#
            );
            // SAFETY: `row < ic*kw` and `0 <= ix < iw` are explicitly guarded.
            let col = unsafe {
                builder.shader(
                    &im2col_shader,
                    &[(c"src", x_4d)],
                    &[(c"output", Tensor::new(col_shape, Scalar::F32)?)],
                    Some([chunk_slices, ic_kw as u32, 1]),
                    None,
                )
            }?;
            builder.matmul(&w_mat, &col[0])
        };

        let y = if ic_kw
            .checked_mul(ow)
            .is_some_and(|n| n <= TEMPORAL_PATCH_ELEMENTS)
        {
            emit_im2col_chunk(builder, &x_4d, 0, ow)?
        } else {
            let max_chunk_w = ((TEMPORAL_PATCH_ELEMENTS / ic_kw) & !3).max(64);
            let mut chunks = Vec::new();
            let mut pos = 0usize;
            while pos < ow {
                let cw = (ow - pos).min(max_chunk_w);
                chunks.push(emit_im2col_chunk(builder, &x_4d, pos, cw)?);
                pos += cw;
            }
            builder.concat(&chunks, 3)?
        };
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Treat NCW as NCHW with a singleton height. The spatial program
    // tiles dense filters and skips out-of-range taps even for nonfinite
    // runtime weights. Grouped and dilated filters use its scalar fallback.
    let x = builder.reshape(x, [batch as i32, ic as i32, 1, iw as i32])?;
    let w = builder.reshape(w, [oc as i32, inputs_per_group as i32, 1, kw as i32])?;
    let bias = bias
        .map(|b| builder.reshape(b, [1, oc as i32, 1, 1]))
        .transpose()?;
    let y = crate::region::spatial::emit_graph_conv3d(
        builder,
        subgroup,
        &x,
        &w,
        bias.as_ref(),
        [1, 1, iw as i32],
        [1, 1, kw as i32],
        [1, 1, ow as i32],
        [1, 1, sw],
        [1, 1, dw],
        [0, 0, pl],
        groups as i32,
        false,
    )?;
    builder.reshape(&y, out_shape)
}
