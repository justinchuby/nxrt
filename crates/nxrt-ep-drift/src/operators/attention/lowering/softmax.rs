use super::*;

pub(crate) fn softmax<B: AttentionBuilder>(
    builder: &mut B,
    scores: B::Port,
    sink: Option<B::Port>,
    exporter: bool,
) -> Result<B::Port> {
    softmax_with_bound(builder, scores, sink, exporter, false, None)
}

// Keep most score tiles within 1 GiB. A query group must stay with its
// KV head, even when that group alone exceeds the target.
pub(super) fn kv_heads_per_tile(heads: i32, kv_heads: i32, queries: i32, keys: i32) -> i32 {
    let per_group = i64::from(heads / kv_heads) * i64::from(queries) * i64::from(keys);
    ((1_i64 << 28) / per_group).clamp(1, i64::from(kv_heads)) as i32
}

#[test]
fn score_tiles_keep_complete_query_groups() {
    assert_eq!(kv_heads_per_tile(8, 4, 1024, 1024), 4);
    assert_eq!(kv_heads_per_tile(128, 64, 2560, 2560), 20);
    assert_eq!(kv_heads_per_tile(64, 2, 4096, 4096), 1);
}

pub(in super::super) fn dense_row_attention(
    builder: &mut crate::drift::builder::Builder,
    query: &crate::drift::builder::Value,
    key: &crate::drift::builder::Value,
    value: &crate::drift::builder::Value,
    scale: f32,
) -> Result<crate::drift::builder::Value> {
    let [_, heads, queries, depth] = query.shape();
    let [_, kh, keys, width] = value.shape();
    let group = heads / kh;
    let per = kv_heads_per_tile(heads, kh, queries, keys);
    let mut parts = vec![];
    for start in (0..kh).step_by(per as usize) {
        let end = (start + per).min(kh);
        let q = builder.slice(
            query,
            [0, start * group, 0, 0],
            [1, end * group, queries, depth],
            [1; 4],
        )?;
        let k = builder.slice(key, [0, start, 0, 0], [1, end, keys, depth], [1; 4])?;
        let v = builder.slice(value, [0, start, 0, 0], [1, end, keys, width], [1; 4])?;
        parts.push(dense_row_tile(builder, &q, &k, &v, scale)?);
    }
    builder.concat(&parts, 1)
}

pub(super) fn dense_score_grid(heads: u32, queries: u32, keys: u32) -> [u32; 3] {
    [queries.div_ceil(2), heads, keys.div_ceil(4)]
}

#[test]
fn dense_scores_cover_partial_pairs_and_key_vectors() {
    for q in 1024..=1027 {
        for k in 1024..=1027 {
            let [pairs, h, blocks] = dense_score_grid(3, q, k);
            assert_eq!(h, 3);
            assert!((q..q + 2).contains(&(2 * pairs)));
            assert!((k..k + 4).contains(&(4 * blocks)));
        }
    }
}

/// Share each key across two queries, then consume probabilities directly
/// without storing a second [heads, queries, keys] tensor. The dot products,
/// exponentials and value accumulation stay in their original FP32 order.
pub(super) fn dense_row_tile(
    builder: &mut crate::drift::builder::Builder,
    query: &crate::drift::builder::Value,
    key: &crate::drift::builder::Value,
    value: &crate::drift::builder::Value,
    scale: f32,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [_, heads, queries, depth] = query.shape();
    let [_, kh, keys, width] = value.shape();
    let group = heads / kh;
    let root = literal(scale.sqrt());
    let slices = depth / 4;
    let outputs = width / 4;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>() * 2;
  int head = ucl::GetGlobalId<1>();
  int block = ucl::GetGlobalId<2>();
  if (x >= {queries} || head >= {heads} || block*4 >= {keys}) return;
  int h = head / {group};
  float4 a = float4(0.0f), b = float4(0.0f);
  for (int d = 0; d < {slices}; ++d) {{
    float4 q = args.query.Read(x, head, d, 0) * {root};
    float4 r = args.query.Read(min(x+1, {queries}-1), head, d, 0) * {root};
    for (int j = 0; j < 4; ++j) {{
      if (block*4+j >= {keys}) break;
      float4 k = args.key.Read(block*4+j, h, d, 0) * {root};
      a[j] += dot(q, k);
      b[j] += dot(r, k);
    }}
  }}
  args.output.Write(a, x, head, block, 0);
  if (x+1 < {queries}) args.output.Write(b, x+1, head, block, 0);
}}
"#
    );
    // SAFETY: the last pair clamps its second read and skips its tail write.
    // Key reads stop at the logical length. Admission requires complete
    // channel slices. Head grouping is exact and all grid tails are checked.
    let logits = unsafe {
        builder.shader(
            &source,
            &[(c"query", query), (c"key", key)],
            &[(
                c"output",
                Tensor::new([1, heads, queries, keys], Scalar::F32)?,
            )],
            Some(dense_score_grid(heads as u32, queries as u32, keys as u32)),
            Some([32, 1, 4]),
        )?
    };
    let source = format!(
        r#"{SOFTMAX_START}{SOFTMAX_MAX}{SOFTMAX_TOTAL}{SOFTMAX_DENOMINATOR}
  float4 sum[{outputs}] = {{}};
{SOFTMAX_PROBABILITIES}
    for (int j = 0; j < 4; ++j) {{
      if (slice * 4 + j < {keys} && result[j] != 0.0f) {{
        #pragma unroll
        for (int d = 0; d < {outputs}; ++d) {{
          sum[d] += result[j] * args.values.Read(slice * 4 + j, y / {group}, d, 0);
        }}
      }}
    }}
  }}
  for (int d = 0; d < {outputs}; ++d) args.output.Write(sum[d], x, y, d, 0);
}}
"#
    );
    // SAFETY: each work item owns a complete output row. Keys and values
    // share the logical length checked even for a nonfinite softmax row.
    let out = unsafe {
        builder.shader(
            &source,
            &[(c"scores", &logits[0]), (c"values", value)],
            &[(
                c"output",
                Tensor::new([1, heads, queries, width], Scalar::F32)?,
            )],
            Some([queries as u32, heads as u32, 1]),
            Some([128, 1, 1]),
        )?
    };
    Ok(out[0].clone())
}

/// Use one SIMD group per row to scan and normalize long attention rows.
/// Broadcast exponentials in key order to keep the scalar FP32 sum.
pub(crate) fn simd_row_softmax(
    builder: &mut crate::drift::builder::Builder,
    scores: crate::drift::builder::Value,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let shape @ [_, heads, queries, _] = scores.shape();
    let source = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGroupId<1>();
  int y = ucl::GetGroupId<2>();
  int lane = ucl::GetLocalId<0>();
  int blocks = args.scores.Slices();
  int keys = args.scores.Channels();
  float peak = -INFINITY;
  int last_nan = -1;
  for (int i = lane; i < blocks; i += 32) {
    float4 s = args.scores.Read(x, y, i, 0);
    for (int j = 0; j < 4; ++j) {
      if (i * 4 + j >= keys) break;
      uint bits = as_type<uint>(s[j]);
      if ((bits & 0x7fffffffu) > 0x7f800000u) last_nan = i * 4 + j;
      else peak = max(peak, s[j]);
    }
  }
  peak = simd_max(peak);
  last_nan = simd_max(last_nan);
  if (last_nan >= 0 || as_type<uint>(peak) == 0xff800000u) {
    float fill = last_nan < 0 ? 0.0f : args.scores.Read(x, y, last_nan >> 2, 0)[last_nan & 3];
    for (int i = lane; i < blocks; i += 32)
      args.output.Write(float4(fill), x, y, i, 0);
    return;
  }
  bool infinite = as_type<uint>(peak) == 0x7f800000u;
  float total = 0.0f;
  for (int base = 0; base < blocks; base += 32) {
    int n = min(32, blocks - base);
    float4 p = float4(0.0f);
    if (lane < n) {
      float4 s = args.scores.Read(x, y, base + lane, 0);
      p = infinite ? select(float4(0.0f), float4(1.0f), s == peak) : exp(s - peak);
      if (base + lane == blocks - 1)
        for (int j = keys - (blocks - 1) * 4; j < 4; ++j) p[j] = 0.0f;
    }
    for (int j = 0; j < n; ++j) {
      float4 w = simd_shuffle(p, ushort(j));
      total += w.x;
      total += w.y;
      total += w.z;
      total += w.w;
    }
  }
  for (int i = lane; i < blocks; i += 32) {
    float4 s = args.scores.Read(x, y, i, 0);
    float4 p = infinite ? select(float4(0.0f), float4(1.0f), s == peak) : exp(s - peak);
    if (i == blocks - 1)
      for (int j = keys - (blocks - 1) * 4; j < 4; ++j) p[j] = 0.0f;
    args.output.Write(p / total, x, y, i, 0);
  }
}
"#;
    // SAFETY: one complete SIMD group per head and query. Every lane
    // addresses a distinct in-bounds vector, including the padded tail.
    let output = unsafe {
        builder.shader(
            source,
            &[(c"scores", &scores)],
            &[(c"output", Tensor::new(shape, Scalar::F32)?)],
            Some([32, queries as u32, heads as u32]),
            Some([32, 1, 1]),
        )?
    };
    Ok(output[0].clone())
}

pub(crate) fn softmax_with_bound<B: AttentionBuilder>(
    builder: &mut B,
    scores: B::Port,
    sink: Option<B::Port>,
    exporter: bool,
    bound: bool,
    mask_limit: Option<B::Port>,
) -> Result<B::Port> {
    let shape @ [_, heads, queries, _] = B::shape(&scores);
    let has_sink = sink.is_some();
    let mut inputs = vec![(c"scores", scores)];
    if let Some(sink) = sink {
        inputs.push((c"sink", sink));
    }
    // Only the paired values kernel can consume a partially written probability row.
    // Preserve a full row on NaN so its propagation remains unchanged.
    let mut max_code = if bound {
        SOFTMAX_MAX.replace(
            "          any = true;",
            "          any = true;\n          last_score_block = slice + 1;",
        )
    } else {
        SOFTMAX_MAX.to_owned()
    };
    if let Some(limit) = mask_limit {
        inputs.push((c"limit", limit));
        max_code = max_code.replace(
            "slice < args.scores.Slices()",
            "slice < args.limit.Read(0, 0, 0, 0).x",
        );
    }
    let mut end_code = [SOFTMAX_DENOMINATOR, SOFTMAX_PROBABILITIES, SOFTMAX_WRITE].concat();
    if bound {
        end_code = end_code.replace("slice < args.scores.Slices()", "slice < last_score_block");
    }
    let code = [
        SOFTMAX_START,
        if has_sink { SOFTMAX_SINK } else { "" },
        if bound {
            "  int last_score_block = 0;\n"
        } else {
            ""
        },
        &max_code,
        if exporter { SOFTMAX_EXPORTER } else { "" },
        if bound {
            "  if (nonfinite) last_score_block = args.scores.Slices();\n"
        } else {
            ""
        },
        SOFTMAX_TOTAL,
        if has_sink { SOFTMAX_SINK_TOTAL } else { "" },
        &end_code,
    ]
    .concat()
    .replace(
        "ucl::Reinterpret<int, float>(args.exporter_nan_bits)",
        &literal(f32::NAN),
    );
    let (shape, code) = if bound {
        // Reserve a separate vector for the count of probability blocks that
        // the paired value pass must visit. Holes within that range remain zero.
        let mut padded = shape;
        let blocks = shape[3].div_euclid(4) + i32::from(shape[3] % 4 != 0);
        padded[3] = (blocks + 1) * 4;
        let loop_start =
            "  for (int slice = 0; slice < last_score_block; ++slice) {\n    float4 result";
        let record_start = format!("  int used_blocks = 0;\n{loop_start}");
        let code = code
            .replace(loop_start, &record_start)
            .replace(
                "    args.output.Write(result, x, y, slice, 0);\n  }",
                "    if (result.x != 0.0f || result.y != 0.0f || result.z != 0.0f || result.w != 0.0f) used_blocks = slice + 1;\n    args.output.Write(result, x, y, slice, 0);\n  }\n  args.output.Write(ucl::Init<float4>(ucl::Convert<float>(used_blocks)), x, y, args.scores.Slices(), 0);",
            );
        (padded, code)
    } else {
        (shape, code)
    };
    builder.emit_attention(&inputs, shape, Some([queries, heads, 1]), &code)
}
