use super::*;

/// Split-K sparse-indexed decode attention reading only the
/// deduplicated ascending key indices `unique_keys[q, 0..counts[q].x]`, bypassing
/// any O(ctx) boolean visibility mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode_sparse_indexed(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    unique_keys: crate::drift::builder::Value,
    counts: crate::drift::builder::Value,
    scale: f32,
    flat_key: Option<([i32; 4], super::super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [_, heads, queries, depth] = query.shape();
    let rows = heads * queries;
    let (query_port, read_query) = if queries == 1 {
        decode_query(query)?
    } else {
        (query, "args.query.Read(qpos, y, d, 0)")
    };
    let [_, kh, keys, width] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    let root_scale = literal(scale.sqrt());
    let negative_infinity = literal(f32::NEG_INFINITY);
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
    // Keep the two alternating key streams and their final merge. With
    // enough query rows, one SIMD group per stream can consume both
    // halves of each packed FP16 vector without changing the sum order.
    let paired = queries > 1
        && rows >= 32
        && v_slices == 64
        && v_groups == 2
        && matches!(flat_value, Some((_, super::super::FlatCache::PackedF16)));
    let slices_per_lane = if paired { 2 } else { 1 };
    let stream_threads = v_group_size / slices_per_lane;
    let wg_threads = stream_threads * v_groups;
    let num_sg = wg_threads / 32;
    // Flat FP16 rows contain two half4 slices per int4. Address the
    // requested slice directly so adjacent lanes need no half selection.
    let read = |tensor: &str, lane: &str, channels: i32, flat| {
        if paired
            && channels % 8 == 0
            && kh
                .checked_mul(keys)
                .and_then(|rows| rows.checked_mul(channels / 4))
                .is_some()
            && matches!(flat, Some((_, super::super::FlatCache::PackedF16)))
        {
            let slices = channels / 4;
            format!(
                "float4(reinterpret_cast<device const half4*>(args.{tensor}.GetHandle())[(value_head * {keys} + token) * {slices} + {lane}])"
            )
        } else {
            decode_read(tensor, lane, channels, keys, flat)
        }
    };
    let read_key = read("key", "d", depth, flat_key);
    let read_value = read("values", "vl", width, flat_value);
    let upper = paired.then(|| read("values", "(vl + 1)", width, flat_value));
    let (init_upper, zero_upper, store_upper, merge_upper) = if paired {
        (
            "float4 upper = float4(0.0f);",
            "args.partial_out.Write(float4(0.0f), split_id, row, vl + 1, 0);",
            "v_merge[vl + 1] = upper;",
            "args.partial_out.Write(upper + v_merge[vl + 1], split_id, row, vl + 1, 0);",
        )
    } else {
        ("", "", "", "")
    };
    // Budget two 16-key tiles per split before doubling the partial buffers.
    // Use capacity, independent of the number of verification rows, so a
    // token has the same reduction tree in decode and verification.
    let capacity = unique_keys.shape()[3].min(keys);
    let splits: usize = if capacity >= 32 * 2 * 16 { 32 } else { 16 };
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
    let v_merge_decl = if v_groups > 1 {
        format!("  threadgroup float4 v_merge[{v_slices}];\n")
    } else {
        String::new()
    };
    let v_merge_code = if v_groups == 2 {
        format!(
            r#"
  if (vg == 1 && vl < {v_slices}) {{
    v_merge[vl] = acc;
    {store_upper}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (vg == 0 && vl < {v_slices}) {{
    float4 merged = acc + v_merge[vl];
    args.partial_out.Write(merged, split_id, row, vl, 0);
    {merge_upper}
  }}"#
        )
    } else if v_groups > 2 {
        format!(
            r#"
  for (int g = 1; g < {v_groups}; ++g) {{
    if (vg == g && vl < {v_slices}) v_merge[vl] = acc;
    ucl::SyncThreads<WorkGroup, Local>();
    if (vg == 0 && vl < {v_slices}) acc += v_merge[vl];
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  if (vg == 0 && vl < {v_slices}) {{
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

    let update = split_tile_update(
        v_groups,
        v_slices,
        "simd_shuffle(key_index, ushort(ti))",
        &read_value,
        upper.as_deref(),
    );
    let split_source = format!(
        r#"
MAIN_FUNCTION($0) {{
{q_sh_decl}{v_merge_decl}  threadgroup float tile_scores[16];
  int row = ucl::GetGlobalId<1>();
  int y = row / {queries};
  int qpos = row % {queries};
  int split_id = ucl::GetGroupId<0>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice >> 5;
  int lane = slice & 31;
  int vg = slice / {stream_threads};
  int vl = (slice % {stream_threads}) * {slices_per_lane};
  int value_head = y / {head_group};

  int n_keys = args.counts.Read(qpos, 0, 0, 0).x;
  int per_split = (n_keys + {splits} - 1) / {splits};
  int u_start = split_id * per_split;
  int u_end = min(u_start + per_split, n_keys);

  if (u_start >= u_end) {{
    if (vg == 0 && vl < {v_slices}) {{
      args.partial_out.Write(ucl::Init<float4>(0.0f), split_id, row, vl, 0);
      {zero_upper}
    }}
    if (slice == 0) {{
      args.partial_ml.Write(float4({negative_infinity}, 0.0f, 0.0f, 0.0f), split_id, row, 0, 0);
    }}
    return;
  }}

{q_sh_load}  float4 acc = ucl::Init<float4>(0.0f);
  {init_upper}
  float m_cur = {negative_infinity};
  float l_cur = 0.0f;
  int any_cur = 0;
  int has_nan = 0;
  float nan_val = 0.0f;

  for (int u0 = u_start; u0 < u_end; u0 += 16) {{
    int tile_len = min(16, u_end - u0);
    // Each subgroup owns a copy of the 16 indices, one per lane.
    int u = u0 + lane;
    int key_index = lane < tile_len ? args.unique_keys.Read(qpos, 0, u >> 2)[u & 3] : 0;
    for (int ti = sg; ti < tile_len; ti += {num_sg}) {{
      int token = simd_shuffle(key_index, ushort(ti));
      float partial = 0.0f;
      for (int d = lane; d < {d_slices}; d += 32) {{
        float4 qv = {load_q};
        float4 kv = {read_key} * {root_scale};
        partial += dot(qv, kv);
      }}
      float sc = ucl::SubGroupReduceAdd(partial);
      if (lane == 0) tile_scores[ti] = sc;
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
    let split_outputs = unsafe {
        builder.shader(
            &split_source,
            &[
                (c"query", &query_port),
                (c"key", &key),
                (c"unique_keys", &unique_keys),
                (c"counts", &counts),
                (c"values", &value),
            ],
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
  int y = row / {queries};
  int qpos = row % {queries};
  // Each SIMD group loads the split statistics together. For 16 splits
  // the upper lanes repeat the lower half, preserving min/max and any.
  // Keep padded value lanes active through the last shuffle.
  int lane = vl % {splits};
  float4 ml = args.partial_ml.Read(lane, row, 0, 0);
  int first_nan = simd_min(ml.w != 0.0f ? lane : {splits});
  float4 out_val = ucl::Init<float4>(0.0f);
  if (first_nan < {splits}) {{
    out_val = float4(simd_shuffle(ml.z, ushort(first_nan)));
  }} else if (simd_any(ml.z != 0.0f)) {{
    float m_global = simd_max(ml.x);
    bool m_global_inf = ucl::Reinterpret<float, uint>(m_global) == 0x7f800000u;
    float weight = ml.z == 0.0f ? 0.0f :
        (m_global_inf ? (ml.x == m_global ? 1.0f : 0.0f) : exp(ml.x - m_global));
    float l_global = 0.0f;
    for (int sp = 0; sp < {splits}; ++sp) {{
      float w = simd_shuffle(weight, ushort(sp));
      l_global += simd_shuffle(ml.y, ushort(sp)) * w;
      if (w != 0.0f && vl < {v_slices}) {{
        out_val = fma(float4(w), args.partial_out.Read(sp, row, vl, 0), out_val);
      }}
    }}
    out_val /= l_global;
  }}
  if (vl >= {v_slices}) return;
  args.output.Write(out_val, qpos, y, vl, 0);
}}
"#
    );
    let reduce_out = unsafe {
        builder.shader(
            &reduce_source,
            &[(c"partial_out", partial_out), (c"partial_ml", partial_ml)],
            &[(
                c"output",
                Tensor::new([1, heads, queries, width], Scalar::F32)?,
            )],
            Some([v_group_size as u32, rows as u32, 1]),
            Some([v_group_size as u32, 1, 1]),
        )?
    };
    Ok(reduce_out
        .into_iter()
        .next()
        .expect("sparse decode attention reduce output"))
}

/// Multi-query sparse-indexed prefill attention reading only each query's
/// deduplicated `unique_keys[q, 0..counts[q].x]`, completely eliminating the
/// O(S * ctx) visibility mask scan. Uses Metal 4 `mpp::tensor_ops` across all
/// GQA query heads sharing one KV head when supported.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_prefill_sparse_indexed(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    value: crate::drift::builder::Value,
    unique_keys: crate::drift::builder::Value,
    counts: crate::drift::builder::Value,
    scale: f32,
    flat_key: Option<([i32; 4], super::super::FlatCache)>,
    flat_value: Option<([i32; 4], super::super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, queries, depth] = query.shape();
    let [_, kv_heads, keys, _] = flat_key.map_or_else(|| key.shape(), |(shape, _)| shape);
    let [_, _, _, vd] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    if b != 1 || queries < 1 || depth % 4 != 0 || vd % 4 != 0 || keys <= 0 {
        return Err(EpError::KernelFailed(
            "sparse-indexed prefill attention requires batch=1 and aligned head dimensions".into(),
        ));
    }
    let head_group = heads / kv_heads;
    let d_slices = (depth / 4) as usize;
    let v_slices = (vd / 4) as usize;

    // Metal 4 Neural Accelerator path: one 128-thread workgroup per (q, kh)
    // evaluates all `head_group` (<= 16) GQA query heads against gathered
    // 32-key FP8/FP16 KV tiles using 16x32 matmul2d.
    if builder.supports_tensor_ops()?
        && (1..=16).contains(&head_group)
        && (32..=256).contains(&depth)
        && depth % 32 == 0
        && (32..=256).contains(&vd)
        && vd % 32 == 0
        && let (Some((_, kf)), Some((_, vf))) = (flat_key, flat_value)
        && kf == vf
        && matches!(
            kf,
            super::super::FlatCache::PackedF16 | super::super::FlatCache::PackedF8E4M3
        )
        && builder.supports_x_workgroup(128)?
        && let Some(PrefillSlab {
            ss_offset,
            sp_offset,
            skv_offset,
            slab_floats,
            ..
        }) = KvTile::Indexed.slab(depth, vd, builder.max_workgroup_bytes()?)
    {
        let fp8 = kf == super::super::FlatCache::PackedF8E4M3;
        let scale_lit = literal(scale);

        let (kv_decls, qk_load, pv_load) = if fp8 {
            let decode_k = crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr(
                "k_head[ulong(toks[ki]) * D_SLICES + s]",
            )
            .replace("D_SLICES", &d_slices.to_string());
            let decode_v = crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr(
                "v_head[ulong(toks[ki]) * V_SLICES + s]",
            )
            .replace("V_SLICES", &v_slices.to_string());
            (
                format!(
                    r#"  device const uint* k_head = (device const uint*)(args.key.GetHandle()) + (ulong(kh) * {keys}) * {d_slices};
  device const uint* v_head = (device const uint*)(args.value.GetHandle()) + (ulong(kh) * {keys}) * {v_slices};"#
                ),
                format!(
                    r#"    for (int idx = local; idx < 32 * {d_slices}; idx += 128) {{
      int ki = idx / {d_slices};
      int s = idx % {d_slices};
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = (ki < tile_n) ? ({decode_k}) : half4(0.0h);
    }}"#
                ),
                format!(
                    r#"    for (int idx = local; idx < 32 * {v_slices}; idx += 128) {{
      int ki = idx / {v_slices};
      int s = idx % {v_slices};
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = (ki < tile_n) ? ({decode_v}) : half4(0.0h);
    }}"#
                ),
            )
        } else {
            (
                format!(
                    r#"  device const half4* k_head = (device const half4*)(args.key.GetHandle()) + (ulong(kh) * {keys}) * {d_slices};
  device const half4* v_head = (device const half4*)(args.value.GetHandle()) + (ulong(kh) * {keys}) * {v_slices};"#
                ),
                format!(
                    r#"    for (int idx = local; idx < 32 * {d_slices}; idx += 128) {{
      int ki = idx / {d_slices};
      int s = idx % {d_slices};
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = (ki < tile_n) ? k_head[ulong(toks[ki]) * {d_slices} + s] : half4(0.0h);
    }}"#
                ),
                format!(
                    r#"    for (int idx = local; idx < 32 * {v_slices}; idx += 128) {{
      int ki = idx / {v_slices};
      int s = idx % {v_slices};
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = (ki < tile_n) ? v_head[ulong(toks[ki]) * {v_slices} + s] : half4(0.0h);
    }}"#
                ),
            )
        };

        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[{slab_floats}];
  threadgroup float sr[16];
  threadgroup int toks[32];
  threadgroup uint tg_rescale[4];
  threadgroup half* sq = reinterpret_cast<threadgroup half*>(slab);
  threadgroup float* ss = slab + {ss_offset};
  threadgroup half* sp = reinterpret_cast<threadgroup half*>(slab + {sp_offset});
  threadgroup half* skv = reinterpret_cast<threadgroup half*>(slab + {skv_offset});
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int q = ucl::GetGroupId<1>();
  int kh = ucl::GetGroupId<2>();
  if (q >= {queries} || kh >= {kv_heads}) return;

  int n_keys = args.counts.Read(q, 0, 0, 0).x;
  if (n_keys <= 0) {{
    for (int idx = local; idx < {head_group} * {v_slices}; idx += 128) {{
      int g = idx / {v_slices};
      int s = idx % {v_slices};
      args.output.Write(float4(0.0f), q, kh * {head_group} + g, s, 0);
    }}
    return;
  }}

  for (int idx = local; idx < 16 * {d_slices}; idx += 128) {{
    int g = idx / {d_slices};
    int s = idx % {d_slices};
    float4 qv = (g < {head_group}) ? (args.query.Read(q, kh * {head_group} + g, s, 0) * {scale_lit}) : float4(0.0f);
    *reinterpret_cast<threadgroup half4*>(sq + idx * 4) = half4(qv);
  }}
  auto tq = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sq, dextents<int32_t, 2>({depth}, 16));
  auto ts = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(32, 16));
  auto tp = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(32, 16));
  auto tk = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({depth}, 32));
  auto tv = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({vd}, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, 32, {depth}, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm_qk;
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, {vd}, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm_pv;
{kv_decls}
  auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
  for (int i = 0; i < co.get_capacity(); ++i) {{
    if (co.is_valid_element(i)) co[i] = 0.0f;
  }}
  float M[4];
  float L[4];
  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {{
    M[jj] = -INFINITY;
    L[jj] = 0.0f;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  for (int u0 = 0; u0 < n_keys; u0 += 32) {{
    int tile_n = min(32, n_keys - u0);
    if (local < 32) {{
      int u = u0 + local;
      toks[local] = (local < tile_n) ? args.unique_keys.Read(q, 0, u >> 2)[u & 3] : 0;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
{qk_load}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_qk.run(tq, tk, ts);
    ucl::SyncThreads<WorkGroup, Local>();
    uint rescale_sg = 0u;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {{
      int g = jj * 4 + sg;
      bool valid = (g < {head_group}) && (lane < tile_n);
      float s = valid ? ss[g * 32 + lane] : -INFINITY;
      float m = simd_max(s);
      float ms = 1.0f;
      if (m > M[jj]) {{
        ms = (M[jj] == -INFINITY) ? 0.0f : exp(M[jj] - m);
        M[jj] = m;
        rescale_sg = 1u;
      }}
      half p = (s == -INFINITY) ? 0.0h : half(exp(s - M[jj]));
      sp[g * 32 + lane] = p;
      L[jj] = L[jj] * ms + simd_sum(float(p));
      if (lane == 0) sr[g] = ms;
    }}
    if (lane == 0) tg_rescale[sg] = rescale_sg;
    ucl::SyncThreads<WorkGroup, Local>();
    if ((tg_rescale[0] | tg_rescale[1] | tg_rescale[2] | tg_rescale[3]) != 0u) {{
      for (int i = 0; i < co.get_capacity(); ++i) {{
        if (co.is_valid_element(i)) {{
          co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }}
      }}
    }}
{pv_load}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_pv.run(tp, tv, co);
    ucl::SyncThreads<WorkGroup, Local>();
  }}

  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {{
    int g = jj * 4 + sg;
    if (lane == 0) sr[g] = (L[jj] > 0.0f) ? (1.0f / L[jj]) : 0.0f;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int i = 0; i < co.get_capacity(); ++i) {{
    if (co.is_valid_element(i)) {{
      co[i] *= sr[co.get_multidimensional_index(i)[1]];
    }}
  }}
  auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>({vd}, 16));
  co.store(tO);
  ucl::SyncThreads<WorkGroup, Local>();
  for (int idx = local; idx < {head_group} * {v_slices}; idx += 128) {{
    int g = idx / {v_slices};
    int s = idx % {v_slices};
    float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + idx * 4);
    args.output.Write(out_v, q, kh * {head_group} + g, s, 0);
  }}
}}
"#
        );
        // SAFETY: one 128-thread workgroup owns (q, kh) and writes disjoint heads.
        let out = unsafe {
            builder.shader(
                &source,
                &[
                    (c"query", &query),
                    (c"key", &key),
                    (c"value", &value),
                    (c"unique_keys", &unique_keys),
                    (c"counts", &counts),
                ],
                &[(
                    c"output",
                    Tensor::new([1, heads, queries, vd], Scalar::F32)?,
                )],
                Some([128, queries as u32, kv_heads as u32]),
                Some([128, 1, 1]),
            )
        }?;
        return Ok(out
            .into_iter()
            .next()
            .expect("Metal 4 sparse prefill attention output"));
    }

    // Portable subgroup-parallel fallback (non-Metal-4 or FP32 KV caches).
    let q_per_lane = d_slices.div_ceil(32);
    let v_per_lane = v_slices.div_ceil(32);
    let half_scale_lit = literal(scale.sqrt());
    let read_key = match flat_key {
        Some((_, storage)) => {
            flat_cache_read("key", &format!("kh * {keys} + token"), "s", depth, storage)
        }
        None => "args.key.Read(token, kh, s, 0)".into(),
    };
    let read_value = match flat_value {
        Some((_, storage)) => {
            flat_cache_read("value", &format!("kh * {keys} + token"), "s", vd, storage)
        }
        None => "args.value.Read(token, kh, s, 0)".into(),
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int q = ucl::GetGroupId<1>();
  int head = ucl::GetGroupId<2>();
  if (q >= {queries} || head >= {heads}) return;
  int kh = head / {head_group};
  int n_keys = args.counts.Read(q, 0, 0, 0).x;
  float4 q_reg[{q_per_lane}];
  for (int i = 0; i < {q_per_lane}; ++i) {{
    int s = lane + i * 32;
    q_reg[i] = (s < {d_slices}) ? (args.query.Read(q, head, s, 0) * {half_scale_lit}) : float4(0.0f);
  }}
  float4 acc[{v_per_lane}];
  for (int i = 0; i < {v_per_lane}; ++i) acc[i] = float4(0.0f);
  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  int any_cur = 0;
  for (int u = 0; u < n_keys; ++u) {{
    int token = args.unique_keys.Read(q, 0, u >> 2)[u & 3];
    float dot_acc = 0.0f;
    for (int i = 0; i < {q_per_lane}; ++i) {{
      int s = lane + i * 32;
      if (s < {d_slices}) {{
        float4 kv = {read_key} * {half_scale_lit};
        dot_acc += dot(q_reg[i], kv);
      }}
    }}
    float sc = ucl::SubGroupReduceAdd(dot_acc);
    uint bits = ucl::Reinterpret<float, uint>(sc);
    if (bits == 0xff800000u) continue;
    float m_new = (any_cur != 0) ? max(m_cur, sc) : sc;
    bool m_new_inf = ucl::Reinterpret<float, uint>(m_new) == 0x7f800000u;
    float alpha = (any_cur == 0) ? 0.0f : (m_new_inf ? (m_cur == m_new ? 1.0f : 0.0f) : exp(m_cur - m_new));
    float p = m_new_inf ? (sc == m_new ? 1.0f : 0.0f) : exp(sc - m_new);
    for (int i = 0; i < {v_per_lane}; ++i) {{
      int s = lane + i * 32;
      if (s < {v_slices}) {{
        acc[i] = fma(float4(p), {read_value}, acc[i] * alpha);
      }}
    }}
    l_cur = l_cur * alpha + p;
    m_cur = m_new;
    any_cur = 1;
  }}
  float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
  for (int i = 0; i < {v_per_lane}; ++i) {{
    int s = lane + i * 32;
    if (s < {v_slices}) {{
      args.output.Write(acc[i] * inv_l, q, head, s, 0);
    }}
  }}
}}
"#
    );
    // SAFETY: one 32-lane subgroup owns (q, head) and writes disjoint slices.
    let out = unsafe {
        builder.shader(
            &source,
            &[
                (c"query", &query),
                (c"key", &key),
                (c"value", &value),
                (c"unique_keys", &unique_keys),
                (c"counts", &counts),
            ],
            &[(
                c"output",
                Tensor::new([1, heads, queries, vd], Scalar::F32)?,
            )],
            Some([32, queries as u32, heads as u32]),
            Some([32, 1, 1]),
        )
    }?;
    Ok(out
        .into_iter()
        .next()
        .expect("sparse prefill attention fallback output"))
}
