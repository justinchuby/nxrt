use super::*;

/// Bind the physical query and its shader coordinates together. An elided
/// reshape can expose heads along width only for a single batch and token.
pub(super) fn decode_query(
    query: crate::drift::builder::Value,
) -> Result<(crate::drift::builder::Value, &'static str)> {
    let [b, heads, q, depth] = query.shape();
    let stored = query.storage_view()?;
    if b == 1 && q == 1 && stored.shape() == [1, 1, heads, depth] {
        Ok((stored, "args.query.Read(y, 0, d, 0)"))
    } else {
        Ok((query, "args.query.Read(0, y, d, 0)"))
    }
}

pub(super) fn decode_read(
    tensor: &str,
    lane: &str,
    channels: i32,
    keys: i32,
    flat: Option<([i32; 4], super::super::FlatCache)>,
) -> String {
    match flat {
        Some((_, storage)) => flat_cache_read(
            tensor,
            &format!("value_head * {keys} + token"),
            lane,
            channels,
            storage,
        ),
        None => format!("args.{tensor}.Read(token, value_head, {lane}, 0)"),
    }
}

#[test]
fn decode_reads_keep_independent_cache_widths_and_lane_names() {
    use super::super::FlatCache;
    assert_eq!(
        decode_read("key", "d", 64, 37, None),
        "args.key.Read(token, value_head, d, 0)"
    );
    for lane in ["vl", "slice"] {
        let read = decode_read(
            "values",
            lane,
            96,
            37,
            Some(([1, 2, 37, 96], FlatCache::PackedF16)),
        );
        assert!(read.contains(&format!("(value_head * 37 + token) * 12 + {lane} / 2")));
    }
    assert_eq!(
        decode_read(
            "key",
            "d",
            64,
            37,
            Some(([1, 2, 37, 64], FlatCache::Float32))
        ),
        "args.key.Read(0, 0, (value_head * 37 + token) * 16 + d, 0)"
    );
}

pub(crate) enum DecodeVisibility {
    Mask(crate::drift::builder::Value),
    Prefix {
        lengths: crate::drift::builder::Value,
        causal: bool,
    },
}

/// Short decode with one workgroup per query and head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    visibility: DecodeVisibility,
    scale: f32,
    mask_limit: Option<crate::drift::builder::Value>,
    flat_key: Option<([i32; 4], super::super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, q, depth] = query.shape();
    let (query_port, read_query) = if q == 1 {
        decode_query(query)?
    } else {
        (query, "args.query.Read(qpos, y, d, 0)")
    };
    let [_, kh, keys, width] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    let root_scale = literal(scale.sqrt());
    let negative_infinity = literal(f32::NEG_INFINITY);
    let read_key = decode_read("key", "d", depth, keys, flat_key);
    let head_group = heads / kh;
    let d_slices = (depth / 4) as usize;
    let v_slices = (width / 4) as usize;
    let base_group = v_slices.div_ceil(32) * 32;
    let wg_threads = if base_group < 128 && builder.supports_x_workgroup(128)? {
        128usize
    } else {
        base_group
    };
    let num_sg = wg_threads / 32;
    let blocks = (keys / 4) as usize;
    let use_q_sh = d_slices <= 128 && (keys as usize) <= 2048;
    let active = if mask_limit.is_some() {
        "args.limit.Read(0, 0, 0, 0).x".to_owned()
    } else {
        blocks.to_string()
    };
    let read_value = decode_read("values", "slice", width, keys, flat_value);
    let q_sh_decl = if use_q_sh {
        format!("  threadgroup float4 q_sh[{d_slices}];\n")
    } else {
        String::new()
    };
    let q_sh_load = if use_q_sh {
        format!(
            "  for (int d = slice; d < {d_slices}; d += {wg_threads}) {{\n    q_sh[d] = {read_query} * {root_scale};\n  }}\n"
        )
    } else {
        String::new()
    };
    let load_q = if use_q_sh {
        "q_sh[d]".to_owned()
    } else {
        format!("({read_query} * {root_scale})")
    };
    let (port, bound, visibility_check) = match &visibility {
        DecodeVisibility::Mask(mask) => (
            (c"mask", mask),
            format!(
                r#"  // Phase 0: find the tight upper bound of visible blocks in parallel.
  int active_blocks = {active};
  int local_last = 0;
  for (int block = slice; block < active_blocks; block += {wg_threads}) {{
    int4 visible = args.mask.Read(0, 0, block, 0);
    if (visible.x != 0 || visible.y != 0 || visible.z != 0 || visible.w != 0) {{
      local_last = block + 1;
    }}
  }}
  int sg_last = simd_max(local_last);
  if (lane == 0) sg_ibuf[sg] = sg_last;
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice == 0) {{
    int eb = 0;
    for (int s = 0; s < {num_sg}; ++s) eb = max(eb, sg_ibuf[s]);
    key_count = eb * 4;
  }}
"#
            ),
            format!(
                r#"int4 visible = args.mask.Read(0, 0, token >> 2, 0);
    if (visible[token & 3] == 0) {{
      if (lane == 0) prob_scalars[token] = {negative_infinity};
      continue;
    }}"#
            ),
        ),
        DecodeVisibility::Prefix { lengths, causal } => {
            let offset = if *causal {
                format!(" - {q} + qpos + 1")
            } else {
                String::new()
            };
            (
                (c"lengths", lengths),
                format!(
                    r#"  if (slice == 0) {{
    int valid = clamp(args.lengths.Read(0, 0, 0, 0).x, 0, {keys});
    key_count = max(0, valid{offset});
  }}
"#
                ),
                String::new(),
            )
        }
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float prob_scalars[{keys}];
{q_sh_decl}  threadgroup float sg_fbuf[{num_sg}];
  threadgroup int sg_ibuf[{num_sg}];
  threadgroup int sg_abuf[{num_sg}];
  threadgroup int sg_nbuf[{num_sg}];
  threadgroup float tg_max;
  threadgroup float tg_total;
  threadgroup float tg_nan;
  threadgroup int key_count;
  threadgroup int used_keys;
  threadgroup int tg_any;
  threadgroup int tg_nf;

  int y = ucl::GetGlobalId<1>();
  int qpos = ucl::GetGlobalId<2>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice / 32;
  int lane = slice % 32;
  int value_head = y / {head_group};

{q_sh_load}{bound}
  if (slice == 0) {{
    used_keys = 0;
    tg_any = 0;
    tg_nf = 0;
    tg_max = 0.0f;
    tg_total = 0.0f;
    tg_nan = 0.0f;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  int effective_keys = key_count;
  // Phase 1: one 32-lane simdgroup per active token reduces Q.K along d.
  for (int token = sg; token < effective_keys; token += {num_sg}) {{
    {visibility_check}
    float partial = 0.0f;
    for (int d = lane; d < {d_slices}; d += 32) {{
      float4 q = {load_q};
      float4 k = {read_key} * {root_scale};
      partial += dot(q, k);
    }}
    float score = ucl::SubGroupReduceAdd(partial);
    if (lane == 0) prob_scalars[token] = score;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  // Phase 2: parallel softmax across all {wg_threads} threads.
  if (effective_keys > 0) {{
    float l_max = {negative_infinity};
    int l_any = 0;
    int l_nf = 0;
    for (int token = slice; token < effective_keys; token += {wg_threads}) {{
      float score = prob_scalars[token];
      uint bits = ucl::Reinterpret<float, uint>(score);
      if ((bits & 0x7fffffffu) > 0x7f800000u) {{
        l_nf = 1;
        tg_nan = score;
      }} else if (bits != 0xff800000u) {{
        if (!l_any || score > l_max) l_max = score;
        l_any = 1;
      }}
    }}
    float sg_m = simd_max(l_max);
    int sg_a = simd_max(l_any);
    int sg_n = simd_max(l_nf);
    if (lane == 0) {{
      sg_fbuf[sg] = sg_m;
      sg_abuf[sg] = sg_a;
      sg_nbuf[sg] = sg_n;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    if (slice == 0) {{
      float m = {negative_infinity};
      int any = 0;
      int nf = 0;
      for (int s = 0; s < {num_sg}; ++s) {{
        if (sg_nbuf[s] != 0) nf = 1;
        if (sg_abuf[s] != 0) {{
          if (!any || sg_fbuf[s] > m) m = sg_fbuf[s];
          any = 1;
        }}
      }}
      tg_max = m;
      tg_any = any;
      tg_nf = nf;
    }}
    ucl::SyncThreads<WorkGroup, Local>();

    if (tg_nf != 0) {{
      float nan_v = tg_nan;
      for (int token = slice; token < {keys}; token += {wg_threads}) {{
        prob_scalars[token] = nan_v;
      }}
      if (slice == 0) used_keys = {keys};
    }} else if (tg_any != 0) {{
      float m = tg_max;
      bool maximum_infinite = ucl::Reinterpret<float, uint>(m) == 0x7f800000u;
      float l_total = 0.0f;
      for (int token = slice; token < effective_keys; token += {wg_threads}) {{
        float s = prob_scalars[token];
        float f = maximum_infinite ? (s == m ? 1.0f : 0.0f) : exp(s - m);
        prob_scalars[token] = f;
        l_total += f;
      }}
      float sg_t = ucl::SubGroupReduceAdd(l_total);
      if (lane == 0) sg_fbuf[sg] = sg_t;
      ucl::SyncThreads<WorkGroup, Local>();
      if (slice == 0) {{
        float tot = 0.0f;
        for (int s = 0; s < {num_sg}; ++s) tot += sg_fbuf[s];
        tg_total = tot;
      }}
      ucl::SyncThreads<WorkGroup, Local>();

      float tot = tg_total;
      if (tot > 0.0f) {{
        int l_used = 0;
        for (int token = slice; token < effective_keys; token += {wg_threads}) {{
          float p = prob_scalars[token] / tot;
          prob_scalars[token] = p;
          if (p != 0.0f) l_used = token + 1;
        }}
        int sg_u = simd_max(l_used);
        if (lane == 0) sg_ibuf[sg] = sg_u;
        ucl::SyncThreads<WorkGroup, Local>();
        if (slice == 0) {{
          int u = 0;
          for (int s = 0; s < {num_sg}; ++s) u = max(u, sg_ibuf[s]);
          used_keys = u;
        }}
      }}
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  // Phase 3: weighted value sum across v_slices lanes.
  if (slice >= {v_slices}) return;
  float4 sum = ucl::Init<float4>(0.0f);
  int limit = used_keys;
  for (int token = 0; token < limit; ++token) {{
    float p = prob_scalars[token];
    if (p != 0.0f) sum += p * {read_value};
  }}
  args.output.Write(sum, qpos, y, slice, 0);
}}
"#
    );
    let output = Tensor::new([b, heads, q, width], Scalar::F32)?;
    // One workgroup owns a query and head. Each active lane writes one output slice.
    let mut inputs = vec![
        (c"query", &query_port),
        (c"key", &key),
        port,
        (c"values", &value),
    ];
    if let Some(limit) = &mask_limit {
        inputs.push((c"limit", limit));
    }
    let outputs = unsafe {
        builder.shader(
            &source,
            &inputs,
            &[(c"output", output)],
            Some([wg_threads as u32, heads as u32, q as u32]),
            Some([wg_threads as u32, 1, 1]),
        )?
    };
    Ok(outputs[0].clone())
}

/// Both split-K layouts reduce the same 16 scores. Only the physical
/// key address differs between a contiguous range and a compact list.
pub(super) fn split_tile_update(
    v_groups: usize,
    v_slices: usize,
    token: &str,
    read_value: &str,
    upper: Option<&str>,
) -> String {
    let scale_upper = if upper.is_some() {
        "upper *= scale_old;"
    } else {
        ""
    };
    let add_upper = upper
        .map(|read| format!("upper = fma(float4(w), {read}, upper);"))
        .unwrap_or_default();
    let negative_infinity = literal(f32::NEG_INFINITY);
    format!(
        r#"    // Each SIMD group sees the same tile. Load and exponentiate one
    // score per participating lane, then broadcast in original token order.
    float sc = lane < tile_len ? tile_scores[lane] : {negative_infinity};
    uint bits = ucl::Reinterpret<float, uint>(sc);
    int first_nan = simd_min((bits & 0x7fffffffu) > 0x7f800000u ? lane : 32);
    if (first_nan < 32) {{
      has_nan = 1;
      nan_val = simd_shuffle(sc, ushort(first_nan));
      break;
    }}
    float m_tile = simd_max(sc);
    if (ucl::Reinterpret<float, uint>(m_tile) != 0xff800000u) {{
      float m_new = any_cur != 0 ? max(m_cur, m_tile) : m_tile;
      bool m_new_inf = ucl::Reinterpret<float, uint>(m_new) == 0x7f800000u;
      float scale_old = any_cur == 0 ? 0.0f : (m_new_inf ? (m_cur == m_new ? 1.0f : 0.0f) : exp(m_cur - m_new));
      acc *= scale_old;
      {scale_upper}
      float weight = bits == 0xff800000u ? 0.0f : (m_new_inf ? (sc == m_new ? 1.0f : 0.0f) : exp(sc - m_new));
      float tile_sum = 0.0f;
      for (int ti = 0; ti < tile_len; ++ti) {{
        tile_sum += simd_shuffle(weight, ushort(ti));
      }}
      for (int ti = vg; ti < tile_len; ti += {v_groups}) {{
        float w = simd_shuffle(weight, ushort(ti));
        int token = {token};
        if (vl < {v_slices} && w != 0.0f) {{
          {add_upper}
          acc = fma(float4(w), {read_value}, acc);
        }}
      }}
      l_cur = l_cur * scale_old + tile_sum;
      m_cur = m_new;
      any_cur = 1;
    }}
"#
    )
}

/// 2-dispatch Split-K FlashDecoding with online softmax for long-context
/// decode (`keys > 256`). Each query row has independent partials for
/// every head and split. Threadgroup storage stays constant as K grows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode_split_k(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    visibility: DecodeVisibility,
    scale: f32,
    mask_limit: Option<crate::drift::builder::Value>,
    flat_key: Option<([i32; 4], super::super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::super::FlatCache)>,
    tail: Option<(crate::drift::builder::Value, crate::drift::builder::Value)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, q, depth] = query.shape();
    let rows = heads * q;
    let (query_port, read_query) = if q == 1 {
        decode_query(query)?
    } else {
        (query, "args.query.Read(qpos, y, d, 0)")
    };
    let [_, kh, keys, width] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    let root_scale = literal(scale.sqrt());
    let negative_infinity = literal(f32::NEG_INFINITY);
    let (read_key, read_value) = if tail.is_some() {
        let past = keys - 1;
        (
            format!(
                "(token=={past} ? args.k_tail.Read(0,value_head,d,0) : args.key.Read(0,0,(value_head*{past}+token)*{}+d,0))",
                depth / 4
            ),
            format!(
                "(token=={past} ? args.v_tail.Read(0,value_head,vl,0) : args.values.Read(0,0,(value_head*{past}+token)*{}+vl,0))",
                width / 4
            ),
        )
    } else {
        (
            decode_read("key", "d", depth, keys, flat_key),
            decode_read("values", "vl", width, keys, flat_value),
        )
    };
    let head_group = heads / kh;
    let d_slices = (depth / 4) as usize;
    let v_slices = (width / 4) as usize;
    let v_group_size = v_slices.div_ceil(32) * 32;
    let wg_threads = if v_group_size <= 64 && builder.supports_x_workgroup(128)? {
        128usize
    } else {
        v_group_size
    };
    let v_groups = wg_threads / v_group_size;
    let num_sg = wg_threads / 32;
    let blocks = (keys / 4) as usize;
    // Even the shortest split-K cache (>256 keys) can distribute 16
    // tiles across independent workgroups. Preserve the reduction order
    // for packed caches: a changed sum can cross a rounding boundary
    // when a later layer stores its K/V and amplify drift across steps.
    let packed = [flat_key, flat_value]
        .into_iter()
        .flatten()
        .any(|(_, storage)| storage != super::super::FlatCache::Float32);
    let splits: usize = if !packed || keys >= 2048 {
        16
    } else if keys >= 1024 {
        8
    } else {
        4
    };
    let use_q_sh = d_slices <= 128;
    let q_sh_decl = if use_q_sh {
        format!("  threadgroup float4 q_sh[{d_slices}];\n")
    } else {
        String::new()
    };
    let q_sh_load = if use_q_sh {
        format!(
            "  for (int d = slice; d < {d_slices}; d += {wg_threads}) {{\n    q_sh[d] = {read_query} * {root_scale};\n  }}\n  ucl::SyncThreads<WorkGroup, Local>();\n"
        )
    } else {
        String::new()
    };
    let load_q = if use_q_sh {
        "q_sh[d]".to_owned()
    } else {
        format!("({read_query} * {root_scale})")
    };
    let active_expr = if mask_limit.is_some() {
        format!("min(args.limit.Read(0, 0, 0, 0).x, {blocks})")
    } else {
        blocks.to_string()
    };
    // Each secondary group publishes to its own row. Reduce in group order
    // after one barrier, preserving the addition order of the serial merge.
    let v_merge_decl = if v_groups > 1 {
        format!(
            "  threadgroup float4 v_merge[{}];\n",
            (v_groups - 1) * v_slices
        )
    } else {
        String::new()
    };
    let v_merge_code = if v_groups > 1 {
        format!(
            r#"
  if (vg > 0 && vl < {v_slices}) v_merge[(vg - 1) * {v_slices} + vl] = acc;
  ucl::SyncThreads<WorkGroup, Local>();
  if (vg == 0 && vl < {v_slices}) {{
    for (int g = 1; g < {v_groups}; ++g) acc += v_merge[(g - 1) * {v_slices} + vl];
    args.partial_out.Write(acc, split_id, row, vl, 0);
  }}"#
        )
    } else {
        format!(
            r#"
  if (vl < {v_slices}) {{
    args.partial_out.Write(acc, split_id, row, vl, 0);
  }}"#
        )
    };

    // A length bounds reads directly. Split the live prefix rather than
    // the reserved capacity, including the partial final vector.
    let (port, bounds, visible) = match &visibility {
        DecodeVisibility::Mask(mask) => (
            (c"mask", mask),
            format!("int active_blocks = {active_expr}; int valid = active_blocks * 4;"),
            "args.mask.Read(0, 0, token >> 2, 0)[token & 3] != 0",
        ),
        DecodeVisibility::Prefix { lengths, causal } => {
            let offset = if *causal {
                format!(" - {q} + qpos + 1")
            } else {
                String::new()
            };
            (
                (c"lengths", lengths),
                format!(
                    "int valid = max(0, clamp(args.lengths.Read(0, 0, 0, 0).x, 0, {keys}){offset}); int active_blocks = (valid + 3) / 4;"
                ),
                "true",
            )
        }
    };
    let update = split_tile_update(v_groups, v_slices, "t0 + ti", &read_value, None);
    let split_source = format!(
        r#"
MAIN_FUNCTION($0) {{
{q_sh_decl}{v_merge_decl}  threadgroup float tile_scores[16];
  int row = ucl::GetGlobalId<1>();
  int y = row / {q};
  int qpos = row % {q};
  int split_id = ucl::GetGroupId<0>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice >> 5;
  int lane = slice & 31;
  int vg = slice / {v_group_size};
  int vl = slice % {v_group_size};
  int value_head = y / {head_group};

  {bounds}
  int blocks_per_split = (active_blocks + {splits} - 1) / {splits};
  int b_start = split_id * blocks_per_split;
  int b_end = min(b_start + blocks_per_split, active_blocks);
  int t_start = b_start * 4;
  int t_end = min(valid, b_end * 4);

  if (t_start >= t_end) {{
    if (vg == 0 && vl < {v_slices}) {{
      float4 zero_v = ucl::Init<float4>(0.0f);
      args.partial_out.Write(zero_v, split_id, row, vl, 0);
    }}
    if (slice == 0) {{
      float4 empty_ml = float4({negative_infinity}, 0.0f, 0.0f, 0.0f);
      args.partial_ml.Write(empty_ml, split_id, row, 0, 0);
    }}
    return;
  }}

{q_sh_load}  float4 acc = ucl::Init<float4>(0.0f);
  float m_cur = {negative_infinity};
  float l_cur = 0.0f;
  int any_cur = 0;
  int has_nan = 0;
  float nan_val = 0.0f;

  for (int t0 = t_start; t0 < t_end; t0 += 16) {{
    int tile_len = min(16, t_end - t0);
    for (int ti = sg; ti < tile_len; ti += {num_sg}) {{
      int token = t0 + ti;
      if ({visible}) {{
        float partial = 0.0f;
        for (int d = lane; d < {d_slices}; d += 32) {{
          float4 qv = {load_q};
          float4 kv = {read_key} * {root_scale};
          partial += dot(qv, kv);
        }}
        float sc = ucl::SubGroupReduceAdd(partial);
        if (lane == 0) tile_scores[ti] = sc;
      }} else {{
        if (lane == 0) tile_scores[ti] = {negative_infinity};
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();

{update}    ucl::SyncThreads<WorkGroup, Local>();
  }}
{v_merge_code}
  if (slice == 0) {{
    float4 ml = float4(m_cur, l_cur, has_nan != 0 ? nan_val : (any_cur != 0 ? 1.0f : 0.0f), has_nan != 0 ? 1.0f : 0.0f);
    args.partial_ml.Write(ml, split_id, row, 0, 0);
  }}
}}
"#
    );

    let partial_out_desc = Tensor::new([1, rows, splits as i32, width], Scalar::F32)?;
    let partial_ml_desc = Tensor::new([1, rows, splits as i32, 4], Scalar::F32)?;
    let mut split_inputs = vec![
        (c"query", &query_port),
        (c"key", &key),
        port,
        (c"values", &value),
    ];
    if let Some((k, v)) = &tail {
        split_inputs.push((c"k_tail", k));
        split_inputs.push((c"v_tail", v));
    }
    if let Some(limit) = &mask_limit {
        split_inputs.push((c"limit", limit));
    }
    let split_outputs = unsafe {
        builder.shader(
            &split_source,
            &split_inputs,
            &[
                (c"partial_out", partial_out_desc),
                (c"partial_ml", partial_ml_desc),
            ],
            Some([(wg_threads * splits) as u32, rows as u32, 1]),
            Some([wg_threads as u32, 1, 1]),
        )?
    };
    let partial_out = &split_outputs[0];
    let partial_ml = &split_outputs[1];

    let reduce_source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int vl = ucl::GetLocalId<0>();
  int row = ucl::GetGlobalId<1>();
  int y = row / {q};
  int qpos = row % {q};
  if (vl >= {v_slices}) return;

  float m_global = {negative_infinity};
  int any_valid = 0;
  int any_nan = 0;
  float nan_val = 0.0f;
  for (int sp = 0; sp < {splits}; ++sp) {{
    float4 ml = args.partial_ml.Read(sp, row, 0, 0);
    if (ml.w != 0.0f) {{
      any_nan = 1;
      nan_val = ml.z;
      break;
    }}
    if (ml.z != 0.0f) {{
      if (!any_valid || ml.x > m_global) m_global = ml.x;
      any_valid = 1;
    }}
  }}
  if (any_nan != 0) {{
    float4 nan_out = float4(nan_val);
    args.output.Write(nan_out, qpos, y, vl, 0);
    return;
  }}
  if (any_valid == 0) {{
    float4 zero_out = ucl::Init<float4>(0.0f);
    args.output.Write(zero_out, qpos, y, vl, 0);
    return;
  }}
  bool m_inf = ucl::Reinterpret<float, uint>(m_global) == 0x7f800000u;
  float l_tot = 0.0f;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int sp = 0; sp < {splits}; ++sp) {{
    float4 ml = args.partial_ml.Read(sp, row, 0, 0);
    if (ml.z != 0.0f) {{
      float sc = m_inf ? (ml.x == m_global ? 1.0f : 0.0f) : exp(ml.x - m_global);
      l_tot += ml.y * sc;
      if (sc != 0.0f) {{
        sum = fma(float4(sc), args.partial_out.Read(sp, row, vl, 0), sum);
      }}
    }}
  }}
  float4 out = l_tot > 0.0f ? (sum / l_tot) : ucl::Init<float4>(0.0f);
  args.output.Write(out, qpos, y, vl, 0);
}}
"#
    );
    let output = Tensor::new([b, heads, q, width], Scalar::F32)?;
    let reduced = unsafe {
        builder.shader(
            &reduce_source,
            &[(c"partial_out", partial_out), (c"partial_ml", partial_ml)],
            &[(c"output", output)],
            Some([v_group_size as u32, rows as u32, 1]),
            Some([v_group_size as u32, 1, 1]),
        )?
    };
    Ok(reduced[0].clone())
}
