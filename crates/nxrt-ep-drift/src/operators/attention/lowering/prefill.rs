use super::*;

// A dense BHWC port normally strides over every key between consecutive
// channel slices. For paired queries spanning at least one full SIMD stripe,
// put the four FP32 lanes read together on the last axis. Neighboring lanes
// then read adjacent vectors. The logical order stays [kv_head, key, channel].
pub(super) fn dense_prefill_layout(
    rows: u32,
    heads: i32,
    keys: i32,
    depth: i32,
    vd: i32,
) -> Option<[[i32; 4]; 2]> {
    if rows != 2 || depth.min(vd) < 32 * 4 || depth % 4 != 0 || vd % 4 != 0 {
        return None;
    }
    let tokens = heads.checked_mul(keys)?;
    Some([depth, vd].map(|width| [1, tokens, width / 4, 4]))
}

#[test]
fn dense_prefill_vectors_keep_key_and_value_widths_independent() {
    assert_eq!(
        dense_prefill_layout(2, 3, 1024, 132, 512),
        Some([[1, 3072, 33, 4], [1, 3072, 128, 4]])
    );
    assert!(dense_prefill_layout(1, 1, 1024, 512, 512).is_none());
    assert!(dense_prefill_layout(2, 1, 1024, 124, 128).is_none());
    assert!(dense_prefill_layout(2, 1, 1024, 128, 129).is_none());
    assert!(dense_prefill_layout(2, 2, i32::MAX, 512, 512).is_none());
}

// At one float4 per SIMD lane the contiguous K/V layout pays for its
// conversion even at shorter lengths. Other widths keep their prior cutoff.
pub(super) fn pair_dense_queries(queries: i32, keys: i32, depth: i32, vd: i32) -> bool {
    (queries >= 1024 && queries % 2 == 0 && keys >= 1024)
        || (queries >= 320 && keys >= 320 && depth == 128 && vd == 128)
}

#[test]
fn dense_pairs_keep_short_cross_attention_on_the_single_row_path() {
    assert!(pair_dense_queries(375, 375, 128, 128));
    assert!(pair_dense_queries(751, 751, 128, 128));
    assert!(!pair_dense_queries(751, 128, 128, 128));
    assert!(!pair_dense_queries(751, 751, 128, 64));
    assert!(pair_dense_queries(1024, 1024, 512, 512));
}

/// FlashAttention-2 prefill kernel for multi-query Metal
/// attention (`queries >= 4`, `depth <= 512`, `vd <= 512`).
///
/// Each 128-thread workgroup runs 4 simdgroups (one or two rows per group,
/// sharing L1 K/V cache across adjacent queries) with online softmax in
/// registers, zero threadgroup memory, zero workgroup barriers, zero O(S*K)
/// score matrix DRAM traffic, and 16-key tile skipping on bool/causal masks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_prefill(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    value: crate::drift::builder::Value,
    mask: Option<(crate::drift::builder::Value, i32, i32)>,
    causal: bool,
    causal_offset: i32,
    window: i32,
    scale: f32,
    flat_key: Option<([i32; 4], super::super::FlatCache)>,
    flat_value: Option<([i32; 4], super::super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, queries, depth] = query.shape();
    let [_, kv_heads, keys, _] = flat_key.map_or_else(|| key.shape(), |(shape, _)| shape);
    let [_, _, _, vd] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    if b != 1
        || queries < 4
        || depth % 4 != 0
        || vd % 4 != 0
        || keys <= 0
        || (mask.is_some() && keys % 4 != 0)
    {
        return Err(EpError::KernelFailed(
            "FlashAttention prefill requires batch=1, queries>=4, and aligned head/key dimensions"
                .into(),
        ));
    }
    let d_slices = (depth / 4) as usize;
    let v_slices = (vd / 4) as usize;
    let allow_m4_dense_f32 =
        std::env::var_os("NXRT_DRIFT_FP16_ATTENTION").as_deref() == Some(std::ffi::OsStr::new("1"));
    let m4_source = match (flat_key, flat_value) {
        (
            Some((_, super::super::FlatCache::PackedF16)),
            Some((_, super::super::FlatCache::PackedF16)),
        ) if keys % 32 == 0 => Some(M4KvSource::PackedF16),
        (
            Some((_, super::super::FlatCache::PackedF8E4M3)),
            Some((_, super::super::FlatCache::PackedF8E4M3)),
        ) if keys % 32 == 0 => Some(M4KvSource::PackedF8E4M3),
        (None, None) if allow_m4_dense_f32 => Some(M4KvSource::DenseF32),
        _ => None,
    };
    if window <= 0
        && let Some(m4_source) = m4_source
        && builder.supports_tensor_ops()?
        && let Some(slab) =
            m4_source.prefill_slab(queries, keys, depth, vd, builder.max_workgroup_bytes()?)
    {
        return score_softmax_value_prefill_m4(
            builder,
            query,
            key,
            value,
            mask,
            causal,
            causal_offset,
            scale,
            kv_heads,
            keys,
            depth,
            vd,
            m4_source,
            slab,
        );
    }
    let q_per_lane = d_slices.div_ceil(32);
    let v_per_lane = v_slices.div_ceil(32);
    // Split scale across Q and K before the dot product to prevent intermediate
    // FP32 overflow on large finite Q/K magnitudes with small scale.
    let half_scale_lit = literal(scale.sqrt());

    // Adjacent dense queries visit identical K/V rows. Unroll them together
    // so each SIMD group can reuse both loads without changing reduction order.
    let dense =
        window <= 0 && mask.is_none() && !causal && flat_key.is_none() && flat_value.is_none();
    let rows = if dense && pair_dense_queries(queries, keys, depth, vd) {
        2
    } else {
        1
    };
    if dense
        && depth == vd
        && builder.supports_tensor_ops()?
        && let Some((source, tiles)) = crate::drift::graph::dense_float_source(
            [heads, kv_heads, queries, keys, depth],
            builder.max_workgroup_bytes()?,
        )
    {
        // dense_float_source bounds both head-token products and requires
        // complete vectors. Preserve the logical order when reshaping V.
        let kv = [1, kv_heads * keys, depth / 4, 4];
        // Scale during the conversion to contiguous rows to retain the
        // overflow protection of the SIMD dot product.
        let pack = |builder: &mut crate::drift::builder::Builder,
                    port: &crate::drift::builder::Value,
                    shape: [i32; 4]| {
            let code = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int t = ucl::GetGlobalId<1>();
  if (s >= {slices} || t >= {tokens}) return;
  float4 x = args.src.Read(t % {len}, t / {len}, s, 0);
  args.dst.Write(x * {half_scale_lit}, s, t, 0, 0);
}}"#,
                slices = shape[2],
                tokens = shape[1],
                len = port.shape()[2]
            );
            // SAFETY: one thread per contiguous vector, preserving head and token order.
            let mut out = unsafe {
                builder.shader(
                    &code,
                    &[(c"src", port)],
                    &[(c"dst", Tensor::new(shape, Scalar::F32)?)],
                    Some([shape[2] as u32, shape[1] as u32, 1]),
                    None,
                )
            }?;
            Ok::<_, EpError>(out.remove(0))
        };
        let q = [1, heads * queries, depth / 4, 4];
        let query = pack(builder, &query, q)?;
        let key = pack(builder, &key, kv)?;
        let value = builder.reshape(&value, kv)?;
        // SAFETY: grouped heads are validated by AttentionSpec. Each group owns
        // its output rows. Compact tiles suppress overlapping tail writes.
        let mut out = unsafe {
            builder.shader(
                &source,
                &[(c"query", &query), (c"key", &key), (c"value", &value)],
                &[(c"output", Tensor::new(q, Scalar::F32)?)],
                Some([128, tiles * heads as u32, 1]),
                Some([128, 1, 1]),
            )
        }?;
        return builder.reshape(&out.remove(0), [1, heads, queries, vd]);
    }
    let layout = dense_prefill_layout(rows, kv_heads, keys, depth, vd);
    let (key, value) = if let Some([k, v]) = layout {
        (builder.reshape(&key, k)?, builder.reshape(&value, v)?)
    } else {
        (key, value)
    };
    let read = |name: &str, width, cache: Option<([i32; 4], super::super::FlatCache)>| match cache {
        Some((_, storage)) => {
            flat_cache_read(name, &format!("kh * {keys} + t"), "s", width, storage)
        }
        None if layout.is_some() => format!("args.{name}.Read(s, kh * {keys} + t, 0, 0)"),
        None => format!("args.{name}.Read(t, kh, s, 0)"),
    };
    let read_key = read("key", depth, flat_key);
    let read_value = read("value", vd, flat_value);

    let (tile_loop_bound, tile_mask_build) = if let Some((_, mh, mq)) = mask {
        let mh_expr = if mh == 1 { "0" } else { "head" };
        let mq_expr = if mq == 1 { "0" } else { "q" };
        (
            format!("{keys}"),
            format!(
                r#"
    uint valid_mask = 0u;
    int t_lim = min(16, {keys} - t0);
    int m_slices = (t_lim + 3) / 4;
    for (int ms = 0; ms < m_slices; ++ms) {{
      int4 mv = args.mask.Read({mq_expr}, {mh_expr}, (t0 >> 2) + ms, 0);
      int base = ms * 4;
      if (base + 0 < t_lim && mv.x != 0) valid_mask |= (1u << (base + 0));
      if (base + 1 < t_lim && mv.y != 0) valid_mask |= (1u << (base + 1));
      if (base + 2 < t_lim && mv.z != 0) valid_mask |= (1u << (base + 2));
      if (base + 3 < t_lim && mv.w != 0) valid_mask |= (1u << (base + 3));
    }}
    if (valid_mask == 0u) continue;
"#
            ),
        )
    } else {
        let end = if causal {
            format!("min({keys}, {causal_offset} + q + 1)")
        } else {
            keys.to_string()
        };
        (
            end,
            r#"
    int t_lim = min(16, k_end - t0);
    uint valid_mask = (t_lim >= 16) ? 0xffffu : ((1u << t_lim) - 1u);
"#
            .to_owned(),
        )
    };
    let start = if window > 0 {
        format!("max(0, q - {})", window - 1)
    } else {
        "0".to_owned()
    };

    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int tid = local & 31;
  int q = (ucl::GetGroupId<1>() * 4 + sg) * {rows};
  int head = ucl::GetGroupId<2>();
  if (q >= {queries} || head >= {heads}) return;
  int kh = (head * {kv_heads}) / {heads};
  float4 q_reg[{rows}][{q_per_lane}];
  float4 o_reg[{rows}][{v_per_lane}];
  float m_i[{rows}], l_i[{rows}];
  #pragma unroll
  for (int r = 0; r < {rows}; ++r) {{
    #pragma unroll
    for (int i = 0; i < {q_per_lane}; ++i) {{
      int s = tid + i * 32;
      q_reg[r][i] = (s < {d_slices}) ? (args.query.Read(min(q + r, {queries} - 1), head, s, 0) * {half_scale_lit}) : float4(0.0f);
    }}
    #pragma unroll
    for (int i = 0; i < {v_per_lane}; ++i) {{
      o_reg[r][i] = float4(0.0f);
    }}
    m_i[r] = -INFINITY;
    l_i[r] = 0.0f;
  }}
  int k_end = {tile_loop_bound};
  for (int t0 = {start}; t0 < k_end; t0 += 16) {{
{tile_mask_build}
    while (valid_mask != 0u) {{
      int dt = int(ctz(valid_mask));
      valid_mask &= (valid_mask - 1u);
      int t = t0 + dt;
      #pragma unroll
      for (int r = 0; r < {rows}; ++r) {{
        float dot_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < {q_per_lane}; ++i) {{
          int s = tid + i * 32;
          if (s < {d_slices}) {{
            float4 kv = ({read_key}) * {half_scale_lit};
            dot_part += dot(q_reg[r][i], kv);
          }}
        }}
        float score = simd_sum(dot_part);
        float m_new = max(m_i[r], score);
        float alpha = (m_i[r] == -INFINITY) ? 0.0f : ((m_new == m_i[r]) ? 1.0f : exp(m_i[r] - m_new));
        float p = (score == m_new && isinf(m_new) && m_new > 0.0f) ? 1.0f : exp(score - m_new);
        float l_new = fma(l_i[r], alpha, p);
        float w_old = (l_new > 0.0f) ? ((l_i[r] * alpha) / l_new) : 0.0f;
        float w_new = (l_new > 0.0f) ? (p / l_new) : 0.0f;
        l_i[r] = l_new;
        m_i[r] = m_new;
        #pragma unroll
        for (int i = 0; i < {v_per_lane}; ++i) {{
          int s = tid + i * 32;
          if (s < {v_slices}) {{
            float4 vv = {read_value};
            o_reg[r][i] = fma(vv, float4(w_new), o_reg[r][i] * w_old);
          }}
        }}
      }}
    }}
  }}
  #pragma unroll
  for (int r = 0; r < {rows}; ++r) {{
    #pragma unroll
    for (int i = 0; i < {v_per_lane}; ++i) {{
      int s = tid + i * 32;
      if (s < {v_slices} && q + r < {queries}) {{
        args.output.Write(o_reg[r][i], q + r, head, s, 0);
      }}
    }}
  }}
}}
"#
    );

    let mut ports = vec![(c"query", &query), (c"key", &key), (c"value", &value)];
    let mask_val;
    if let Some((m, _, _)) = mask {
        mask_val = m;
        ports.push((c"mask", &mask_val));
    }
    // SAFETY: validated aligned Q/K/V/mask extents; each simdgroup writes its
    // unique (q, head, s) slice within [1, heads, queries, vd].
    let out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(
                c"output",
                Tensor::new([1, heads, queries, vd], Scalar::F32)?,
            )],
            Some([128, (queries as u32).div_ceil(4 * rows), heads as u32]),
            Some([128, 1, 1]),
        )
    }?;
    Ok(out
        .into_iter()
        .next()
        .expect("FlashAttention prefill output"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum M4KvSource {
    PackedF16,
    PackedF8E4M3,
    DenseF32,
}

pub(super) struct PrefillSlab {
    pub(super) ss_offset: i32,
    pub(super) sp_offset: i32,
    pub(super) skv_offset: i32,
    pub(super) main_floats: i32,
    pub(super) slab_floats: i32,
}

pub(super) enum KvTile {
    Direct,
    Staged,
    Indexed,
}

impl KvTile {
    // Callers validate tile geometry before computing offsets.
    pub(super) fn slab(self, depth: i32, vd: i32, available: u32) -> Option<PrefillSlab> {
        let sq_floats = (16 * depth) / 2;
        let ss_offset = sq_floats;
        let sp_offset = ss_offset + 16 * 32;
        let skv_offset = sp_offset + (16 * 32) / 2;
        let staged_kv = !matches!(self, Self::Direct);
        let main_floats = if staged_kv {
            skv_offset + (32 * depth.max(vd)) / 2
        } else {
            skv_offset
        };
        // A 16 x 512 float output occupies the full 32 KiB. Retire the row
        // factors and SIMD flags before reusing their space for the final store.
        let (slab_floats, extra) = match self {
            // Sparse kernels keep row scales, key indices and flags outside the slab.
            Self::Indexed => (main_floats.max(16 * vd), 16 + 32 + 4),
            _ => ((main_floats + 16 + 4 + 4).max(16 * vd), 0),
        };
        ((slab_floats + extra) as u32 * 4 <= available).then_some(PrefillSlab {
            ss_offset,
            sp_offset,
            skv_offset,
            main_floats,
            slab_floats,
        })
    }
}
impl M4KvSource {
    pub(super) fn prefill_slab(
        self,
        queries: i32,
        keys: i32,
        depth: i32,
        vd: i32,
        available: u32,
    ) -> Option<PrefillSlab> {
        if !self.supports_prefill(queries, keys, depth, vd) {
            return None;
        }
        let tile = match self {
            Self::PackedF16 => KvTile::Direct,
            _ => KvTile::Staged,
        };
        tile.slab(depth, vd, available)
    }

    fn supports_prefill(self, queries: i32, keys: i32, depth: i32, vd: i32) -> bool {
        // Only packed half reads both tiles directly from device memory.
        // The wide accumulator pays off only on longer prefills.
        if depth == 512 && vd == 512 {
            return self == Self::PackedF16 && queries >= 256 && keys >= 256;
        }
        queries >= 16
            && [depth, vd]
                .into_iter()
                .all(|n| (32..=256).contains(&n) && n % 32 == 0)
    }
}

#[test]
fn prefill_checks_peak_shared_storage_before_emission() {
    use M4KvSource::*;
    assert!(KvTile::Indexed.slab(256, 256, 27855).is_none());
    assert!(KvTile::Indexed.slab(256, 256, 27856).is_some());
    for (source, d, v, bytes) in [
        (PackedF16, 512, 512, 32768),
        (PackedF16, 256, 256, 16384),
        (PackedF8E4M3, 256, 128, 27744),
        (DenseF32, 128, 256, 23648),
    ] {
        assert!(source.prefill_slab(256, 256, d, v, bytes - 1).is_none());
        assert_eq!(
            source
                .prefill_slab(256, 256, d, v, bytes)
                .unwrap()
                .slab_floats as u32
                * 4,
            bytes
        );
    }
}

#[test]
fn wide_m4_prefill_requires_direct_kv_tiles_and_long_rows() {
    use M4KvSource::*;
    for source in [PackedF16, PackedF8E4M3, DenseF32] {
        assert!(source.supports_prefill(16, 64, 256, 256));
        assert_eq!(
            source.supports_prefill(256, 256, 512, 512),
            source == PackedF16
        );
    }
    for (q, k, d, v) in [
        (255, 256, 512, 512),
        (256, 224, 512, 512),
        (256, 256, 512, 256),
        (256, 256, 256, 512),
        (256, 256, 511, 511),
    ] {
        assert!(!PackedF16.supports_prefill(q, k, d, v));
    }
}

/// Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) FlashAttention-2
/// prefill kernel over `PackedF16`, `PackedF8E4M3`, or dense FP32 KV tensors
/// (`BQ=16, BC=32`).
#[allow(clippy::too_many_arguments)]
fn score_softmax_value_prefill_m4(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    value: crate::drift::builder::Value,
    mask: Option<(crate::drift::builder::Value, i32, i32)>,
    causal: bool,
    causal_offset: i32,
    scale: f32,
    kv_heads: i32,
    keys: i32,
    depth: i32,
    vd: i32,
    kv_source: M4KvSource,
    slab: PrefillSlab,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [_, heads, queries, _] = query.shape();
    let d_slices = depth / 4;
    let v_slices = vd / 4;
    let PrefillSlab {
        ss_offset,
        sp_offset,
        skv_offset,
        main_floats,
        slab_floats,
    } = slab;
    // Split scale across Q and K for dense FP32 inputs to avoid FP16 overflow on
    // large query/key magnitudes while keeping PackedF16/FP8 exact with existing paths.
    let q_scale_lit = if matches!(kv_source, M4KvSource::DenseF32) {
        literal(scale.sqrt())
    } else {
        literal(scale)
    };
    let k_scale_lit = literal(scale.sqrt());

    let (kv_decls, qk_run, pv_run) = match kv_source {
        M4KvSource::PackedF8E4M3 => {
            let decode_k =
                crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr("k_tile[idx]");
            let decode_v =
                crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr("v_tile[idx]");
            (
                format!(
                    r#"  threadgroup half* skv = reinterpret_cast<threadgroup half*>(slab + {skv_offset});
  device const uint* k_head = (device const uint*)(args.key.GetHandle()) + (ulong(kh) * {keys}) * {d_slices};
  device const uint* v_head = (device const uint*)(args.value.GetHandle()) + (ulong(kh) * {keys}) * {v_slices};
  auto tk = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({depth}, 32));
  auto tv = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({vd}, 32));
  auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();"#
                ),
                format!(
                    r#"    device const uint* k_tile = k_head + ulong(t0) * {d_slices};
    for (int idx = local; idx < 32 * {d_slices}; idx += 128) {{
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = {decode_k};
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_qk.run(tq, tk, ts);"#
                ),
                format!(
                    r#"    device const uint* v_tile = v_head + ulong(t0) * {v_slices};
    for (int idx = local; idx < 32 * {v_slices}; idx += 128) {{
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = {decode_v};
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_pv.run(tp, tv, co);"#
                ),
            )
        }
        M4KvSource::DenseF32 => (
            format!(
                r#"  threadgroup half* skv = reinterpret_cast<threadgroup half*>(slab + {skv_offset});
  auto tk = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({depth}, 32));
  auto tv = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(skv, dextents<int32_t, 2>({vd}, 32));
  auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();"#
            ),
            format!(
                r#"    for (int idx = local; idx < 32 * {d_slices}; idx += 128) {{
      int ti = idx / {d_slices};
      int s = idx % {d_slices};
      int tk_pos = t0 + ti;
      float4 kv = (tk_pos < {keys}) ? (args.key.Read(tk_pos, kh, s, 0) * {k_scale_lit}) : float4(0.0f);
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = half4(kv);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_qk.run(tq, tk, ts);"#
            ),
            format!(
                r#"    for (int idx = local; idx < 32 * {v_slices}; idx += 128) {{
      int ti = idx / {v_slices};
      int s = idx % {v_slices};
      int tv_pos = t0 + ti;
      float4 vv = (tv_pos < {keys}) ? args.value.Read(tv_pos, kh, s, 0) : float4(0.0f);
      *reinterpret_cast<threadgroup half4*>(skv + idx * 4) = half4(vv);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    mm_pv.run(tp, tv, co);"#
            ),
        ),
        M4KvSource::PackedF16 => (
            format!(
                r#"  device half* k_head = (device half*)(args.key.GetHandle()) + (ulong(kh) * {keys}) * {depth};
  device half* v_head = (device half*)(args.value.GetHandle()) + (ulong(kh) * {keys}) * {vd};
  auto tv0 = tensor(v_head, dextents<int32_t, 2>({vd}, 32));
  auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();"#
            ),
            format!(
                r#"    auto tk = tensor(k_head + ulong(t0) * {depth}, dextents<int32_t, 2>({depth}, 32));
    mm_qk.run(tq, tk, ts);"#
            ),
            format!(
                r#"    auto tv = tensor(v_head + ulong(t0) * {vd}, dextents<int32_t, 2>({vd}, 32));
    mm_pv.run(tp, tv, co);"#
            ),
        ),
    };

    let (k_end_expr, valid_expr) = if let Some((_, mh, mq)) = mask {
        let mh_expr = if mh == 1 { "0" } else { "head" };
        let mq_expr = if mq == 1 { "0" } else { "qr" };
        (
            format!("{keys}"),
            format!(
                "(qr < {queries}) && (t < {keys}) && (args.mask.Read({mq_expr}, {mh_expr}, t >> 2, 0)[t & 3] != 0)"
            ),
        )
    } else if causal {
        (
            format!("min({keys}, {causal_offset} + q0 + 16)"),
            format!("(qr < {queries}) && (t < {keys}) && (t <= {causal_offset} + qr)"),
        )
    } else {
        (
            format!("{keys}"),
            format!("(qr < {queries}) && (t < {keys})"),
        )
    };

    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[{slab_floats}];
  threadgroup float* sr = slab + {main_floats};
  threadgroup uint* tg_any = reinterpret_cast<threadgroup uint*>(sr + 16);
  threadgroup uint* tg_rescale = tg_any + 4;
  threadgroup half* sq = reinterpret_cast<threadgroup half*>(slab);
  threadgroup float* ss = slab + {ss_offset};
  threadgroup half* sp = reinterpret_cast<threadgroup half*>(slab + {sp_offset});
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int q0 = ucl::GetGroupId<1>() * 16;
  int head = ucl::GetGroupId<2>();
  if (q0 >= {queries} || head >= {heads}) return;
  int kh = (head * {kv_heads}) / {heads};
  for (int idx = local; idx < 16 * {d_slices}; idx += 128) {{
    int j = idx / {d_slices};
    int s = idx % {d_slices};
    int qr = q0 + j;
    float4 qv = (qr < {queries}) ? (args.query.Read(qr, head, s, 0) * {q_scale_lit}) : float4(0.0f);
    *reinterpret_cast<threadgroup half4*>(sq + idx * 4) = half4(qv);
  }}
  auto tq = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sq, dextents<int32_t, 2>({depth}, 16));
  auto ts = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(32, 16));
  auto tp = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(32, 16));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, 32, {depth}, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm_qk;
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(16, {vd}, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm_pv;
{kv_decls}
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
  int k_end = {k_end_expr};
  for (int t0 = 0; t0 < k_end; t0 += 32) {{
    int t = t0 + lane;
    bool valid_k[4];
    uint any_sg = 0u;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {{
      int j = jj * 4 + sg;
      int qr = q0 + j;
      bool v = {valid_expr};
      valid_k[jj] = v;
      any_sg |= (v ? 1u : 0u);
    }}
    any_sg = simd_or(any_sg);
    if (lane == 0) tg_any[sg] = any_sg;
    ucl::SyncThreads<WorkGroup, Local>();
    if ((tg_any[0] | tg_any[1] | tg_any[2] | tg_any[3]) == 0u) {{
      ucl::SyncThreads<WorkGroup, Local>();
      continue;
    }}
{qk_run}
    ucl::SyncThreads<WorkGroup, Local>();
    uint rescale_sg = 0u;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {{
      int j = jj * 4 + sg;
      float s = valid_k[jj] ? ss[j * 32 + lane] : -INFINITY;
      float m = simd_max(s);
      float ms = 1.0f;
      if (m > M[jj]) {{
        ms = (M[jj] == -INFINITY) ? 0.0f : exp(M[jj] - m);
        M[jj] = m;
        rescale_sg = 1u;
      }}
      half p = (s == -INFINITY) ? 0.0h : half(exp(s - M[jj]));
      sp[j * 32 + lane] = p;
      L[jj] = L[jj] * ms + simd_sum(float(p));
      if (lane == 0) sr[j] = ms;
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
{pv_run}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {{
    int j = jj * 4 + sg;
    if (lane == 0) sr[j] = (L[jj] > 0.0f) ? (1.0f / L[jj]) : 0.0f;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int i = 0; i < co.get_capacity(); ++i) {{
    if (co.is_valid_element(i)) {{
      co[i] *= sr[co.get_multidimensional_index(i)[1]];
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>({vd}, 16));
  co.store(tO);
  ucl::SyncThreads<WorkGroup, Local>();
  for (int idx = local; idx < 16 * {v_slices}; idx += 128) {{
    int j = idx / {v_slices};
    int s = idx % {v_slices};
    int qr = q0 + j;
    if (qr < {queries}) {{
      float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + idx * 4);
      args.output.Write(out_v, qr, head, s, 0);
    }}
  }}
}}
"#
    );

    let mut ports = vec![(c"query", &query), (c"key", &key), (c"value", &value)];
    let mask_val;
    if let Some((m, _, _)) = mask {
        mask_val = m;
        ports.push((c"mask", &mask_val));
    }
    // SAFETY: validated aligned PackedF16 KV and query/mask extents; each
    // workgroup writes its disjoint 16-query tile of [1, heads, queries, vd].
    let out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(
                c"output",
                Tensor::new([1, heads, queries, vd], Scalar::F32)?,
            )],
            Some([128, (queries as u32).div_ceil(16), heads as u32]),
            Some([128, 1, 1]),
        )
    }?;
    Ok(out
        .into_iter()
        .next()
        .expect("Metal 4 FlashAttention prefill output"))
}
