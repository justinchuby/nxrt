use super::*;

pub(crate) fn scores<B: AttentionBuilder>(
    builder: &mut B,
    query: B::Port,
    key: B::Port,
    o: ScoreOptions<B::Port>,
) -> Result<B::Port> {
    scores_with_cache(builder, query, key, o, CacheLayout::Dense, None, None)
}

pub(super) fn flat_cache_read(
    tensor: &str,
    row: &str,
    slice: &str,
    channels: i32,
    storage: super::super::FlatCache,
) -> String {
    match storage {
        super::super::FlatCache::Float32 => {
            format!(
                "args.{tensor}.Read(0, 0, ({row}) * {} + {slice}, 0)",
                channels / 4
            )
        }
        super::super::FlatCache::PackedF16 => {
            let words = format!(
                "args.{tensor}.Read(0, 0, ({row}) * {} + {slice} / 2, 0)",
                channels / 8
            );
            format!(
                "ucl::Convert<float4>(ucl::Reinterpret<int2, half4>((({slice} & 1) == 0) ? {words}.xy : {words}.zw))"
            )
        }
        super::super::FlatCache::PackedF8E4M3 => {
            let word = format!(
                "ucl::Reinterpret<int, uint>(args.{tensor}.Read(0, 0, ({row}) * {} + ({slice}) / 4, 0)[({slice}) & 3])",
                channels / 16
            );
            format!(
                "float4({})",
                crate::region::word_cast_shader::unpack_f8e4m3_u32_to_half4_expr(&word)
            )
        }
    }
}

// Logical K/V rows may come from one native tensor, flat storage, or a
// flat prefix with a separately projected tail. Scores and values must
// use the same row addressing and see the full logical sequence length.
pub(in super::super) enum CacheLayout<P> {
    Dense,
    Indexed {
        table: P,
        pages: super::super::indexed::Pages,
        batches: i32,
        kv_heads: i32,
        width: i32,
    },
    Flat([i32; 4], super::super::FlatCache),
    Append {
        prefix: P,
        tokens: i32,
    },
}

impl<P> From<Option<([i32; 4], super::super::FlatCache)>> for CacheLayout<P> {
    fn from(layout: Option<([i32; 4], super::super::FlatCache)>) -> Self {
        layout.map_or(Self::Dense, |(shape, kind)| Self::Flat(shape, kind))
    }
}

// Drift stores channel slices ahead of spatial rows. A flat port keeps
// the caller's [page, token, head, vector] order and permits direct upload.
// An incomplete vector needs Drift's per-row padding instead. Decide
// separately for K and V, which can have different head widths.
pub(super) fn indexed_shape(
    pages: super::super::indexed::Pages,
    heads: i32,
    width: i32,
) -> [i32; 4] {
    // The planner checks the entire physical pool against the i32 limit.
    let rows = pages.size * heads;
    if width % 4 == 0 {
        [1, 1, 1, pages.count * rows * width]
    } else {
        [1, pages.count, rows, width]
    }
}

// The batch selects the table row, the local KV head selects the
// interleaved vector within each physical token.
pub(super) fn indexed_read(
    pages: super::super::indexed::Pages,
    kv_heads: i32,
    width: i32,
    [tensor, position, head, slice]: [&str; 4],
) -> String {
    let size = pages.size;
    let cols = pages.columns;
    let index = format!("({head} / {kv_heads} * {cols} + {position} / {size})");
    let page = format!("args.blocks.Read(0, 0, {index} / 4, 0)[{index} % 4]");
    let row = format!("({position} % {size}) * {kv_heads} + {head} % {kv_heads}");
    if width % 4 == 0 {
        let physical = format!("{page} * {} + {row}", size * kv_heads);
        flat_cache_read(
            tensor,
            &physical,
            slice,
            width,
            super::super::FlatCache::Float32,
        )
    } else {
        format!("args.{tensor}.Read({row}, {page}, {slice}, 0)")
    }
}

impl<P> CacheLayout<P> {
    pub(super) fn append(
        prefix: P,
        shape: [i32; 4],
        heads: i32,
        tokens: i32,
        width: i32,
    ) -> Option<Self> {
        let words = heads.checked_mul(tokens)?.checked_mul(width)?;
        (width % 4 == 0 && shape == [1, 1, 1, words]).then_some(Self::Append { prefix, tokens })
    }

    pub(super) fn bind(
        self,
        mut shape: [i32; 4],
        inputs: &mut Vec<(&'static std::ffi::CStr, P)>,
        [tensor, position, head, slice]: [&str; 4],
    ) -> ([i32; 4], Option<String>) {
        let (source, length, storage) = match self {
            Self::Dense => return (shape, None),
            Self::Indexed {
                table,
                pages,
                batches,
                kv_heads,
                width,
            } => {
                inputs.push((c"blocks", table));
                let cols = pages.columns;
                let size = pages.size;
                let read = indexed_read(pages, kv_heads, width, [tensor, position, head, slice]);
                return ([1, batches * kv_heads, cols * size, width], Some(read));
            }
            Self::Flat(full, kind) => {
                shape = full;
                (tensor, full[2], kind)
            }
            Self::Append { prefix, tokens } => {
                inputs.push((c"prefix", prefix));
                shape[2] += tokens;
                ("prefix", tokens, super::super::FlatCache::Float32)
            }
        };
        let cached = flat_cache_read(
            source,
            &format!("{head} * {length} + {position}"),
            slice,
            shape[3],
            storage,
        );
        let read = if length == shape[2] {
            cached
        } else {
            format!(
                "({position} < {length} ? {cached} : args.{tensor}.Read({position} - {length}, {head}, {slice}, 0))"
            )
        };
        (shape, Some(read))
    }
}

pub(in super::super) fn flat_prefix(
    port: &crate::drift::builder::Value,
    heads: i32,
    tokens: i32,
    width: i32,
) -> Result<Option<CacheLayout<crate::drift::builder::Value>>> {
    let prefix = port.storage_view()?;
    let shape = prefix.shape();
    Ok(CacheLayout::append(prefix, shape, heads, tokens, width))
}

#[test]
fn indexed_ports_keep_logical_width_and_time_independent_of_storage() {
    use super::super::indexed::{MaskStorage, Pages};
    let pages = Pages {
        count: 5,
        size: 16,
        columns: 3,
        mask_storage: MaskStorage::Bias,
        log_normalizer: false,
        bounds: None,
    };
    for (width, expected) in [(12, [1, 1, 1, 5 * 16 * 2 * 12]), (7, [1, 5, 32, 7])] {
        let physical = indexed_shape(pages, 2, width);
        assert_eq!(physical, expected);
        let layout = CacheLayout::Indexed {
            table: 2,
            pages,
            batches: 2,
            kv_heads: 2,
            width,
        };
        let mut inputs = vec![(c"values", 1)];
        let (logical, read) = layout.bind(
            physical,
            &mut inputs,
            ["values", "token", "value_head", "slice"],
        );
        assert_eq!(logical, [1, 4, 48, width]);
        assert_eq!(inputs, [(c"values", 1), (c"blocks", 2)]);
        assert!(read.is_some());
    }
}

#[test]
fn flat_prefix_requires_exact_vector_storage_and_extends_only_time() {
    for width in [4, 12] {
        let mut inputs = vec![(c"values", 1)];
        let layout = CacheLayout::append(2, [1, 1, 1, 6 * 7 * width], 6, 7, width).unwrap();
        let (shape, read) = layout.bind(
            [1, 6, 3, width],
            &mut inputs,
            ["values", "token", "value_head", "slice"],
        );
        assert_eq!(shape, [1, 6, 10, width]);
        assert_eq!(inputs, [(c"values", 1), (c"prefix", 2)]);
        assert!(read.is_some());
    }
    assert!(CacheLayout::append((), [1, 6, 7, 4], 6, 7, 4).is_none());
    assert!(CacheLayout::append((), [1, 1, 1, 168], 6, 8, 4).is_none());
    assert!(CacheLayout::append((), [1, 1, 1, 126], 6, 7, 3).is_none());
    assert!(CacheLayout::append((), [1, 1, 1, 4], 2, i32::MAX, 4).is_none());
}

// Padding and bounds broadcast independently. The limits are addressed
// by logical query position even when the padding row has width one.
pub(super) fn read_bounds([b, h, q, _]: [i32; 4], heads: i32) -> String {
    let batch = if b == 1 { "0" } else { "batch" };
    let head = if h == 1 {
        "0".to_owned()
    } else {
        format!("head % {heads}")
    };
    let row = if q == 1 { "0" } else { "qpos" };
    format!("args.limits.Read({row}, {batch} * {h} + {head}, 0, 0)")
}

pub(in super::super) fn scores_with_cache<B: AttentionBuilder>(
    builder: &mut B,
    query: B::Port,
    key: B::Port,
    o: ScoreOptions<B::Port>,
    layout: CacheLayout<B::Port>,
    mask_limit: Option<B::Port>,
    limits: Option<(B::Port, [i32; 4])>,
) -> Result<B::Port> {
    let [b, h, q, _] = B::shape(&query);
    let physical = B::shape(&key);
    use super::super::indexed::MaskStorage;
    let storage = match &layout {
        CacheLayout::Indexed { pages, .. } => pages.mask_storage,
        _ => MaskStorage::Bias,
    };
    let packed = storage == MaskStorage::Packed;
    let interval = limits.as_ref().is_some_and(|(_, shape)| shape[3] == 2);
    let mut inputs = vec![(c"query", query), (c"key", key)];
    let ([_, kh, k, key_width], read_key) =
        layout.bind(physical, &mut inputs, ["key", "kpos", "key_head", "d"]);
    // A score slice covers four keys. Reuse the query read across valid
    // lanes while retaining the order of the depth reduction for each key.
    let reuse_query = q == 1
        && limits.is_none()
        && key_width % 4 == 0
        && k % 4 == 0
        && o.lengths.is_none()
        && o.right.is_none()
        && !o.bfloat
        && !o.exporter_bias
        && !o.empty_external_bias
        && o.padding.is_none()
        && o.window <= 0
        && o.softcap == 0.0;
    let mut code = String::from(SCORE_START);
    if let Some(limit) = mask_limit {
        inputs.push((c"limit", limit));
        code.push_str("if (slice >= args.limit.Read(0, 0, 0, 0).x) return;\n");
    }
    if packed {
        code.push_str(MASK_PACKED);
    }
    if reuse_query
        && o.mask.as_ref().is_some_and(|mask| {
            mask.boolean && !mask.scalar && (packed || B::shape(&mask.tensor)[3] == k)
        })
    {
        let mask = o.mask.expect("reuse query requires a boolean mask");
        inputs.push((c"mask", mask.tensor));
        let scale = literal(if o.split_scale { o.scale.sqrt() } else { 1.0 });
        let score_scale = literal(if o.split_scale { 1.0 } else { o.scale });
        let neg_inf = literal(f32::NEG_INFINITY);
        let mb = if mask.batches == 1 { "0" } else { "batch" };
        let mh = if mask.heads == 1 {
            "0"
        } else {
            "head % args.query_heads"
        };
        let read_key = read_key
            .as_deref()
            .unwrap_or("args.key.Read(kpos, key_head, d, 0)");
        if !packed {
            code.push_str(&format!(
                "int4 visible = args.mask.Read(0, {mb} * args.mask_heads + {mh}, slice, 0);\n"
            ));
        }
        code.push_str(&format!(
            r#"
  float4 result = ucl::Init<float4>(0.0f);
  if (visible.x != 0 || visible.y != 0 || visible.z != 0 || visible.w != 0) {{
    for (int d = 0; d < args.query.Slices(); ++d) {{
      float4 q = args.query.Read(qpos, head, d, 0) * {scale};
      #pragma unroll
      for (int lane = 0; lane < 4; ++lane) {{
        if (visible[lane] != 0) {{
          int kpos = slice * 4 + lane;
          float4 key = {read_key} * {scale};
          result[lane] += dot(q, key);
        }}
      }}
    }}
  }}
  for (int lane = 0; lane < 4; ++lane) {{
    result[lane] = visible[lane] == 0 ? {neg_inf} : result[lane] * {score_scale};
  }}
  args.output.Write(result, qpos, head, slice, 0);
}}
"#
        ));
        code = specialize(
            code,
            &[
                ("query_heads", o.query_heads),
                ("head_group", h / kh),
                ("causal_offset", 0),
                ("mask_batches", mask.batches),
                ("scalar_mask", 0),
                ("mask_heads", mask.heads),
            ],
        );
        return builder.emit_attention(&inputs, [b, h, q, k], None, &code);
    }
    if let Some(lengths) = o.lengths {
        inputs.push((c"lengths", lengths));
        code.push_str(SCORE_LENGTHS);
    }
    if let Some((port, shape)) = limits {
        inputs.push((c"limits", port));
        // Keep the original length for aligning the causal/window frontier.
        let read = read_bounds(shape, o.query_heads);
        code.push_str(&format!("int4 bounds = {read};\n"));
        code.push_str(if interval {
            "valid = min(valid, bounds.y);\n"
        } else {
            "valid = min(valid, bounds.x);\n"
        });
    }
    code.push_str(SCORE_BOUNDS);
    if interval {
        code.push_str("blocked = blocked || kpos < bounds.x;\n");
    }
    if o.window > 0 {
        code.push_str(SCORE_WINDOW);
    }
    if o.exporter_bias && o.right.is_some() {
        code.push_str("{\n");
    } else {
        code.push_str(SCORE_BLOCKED);
    }
    // A plain boolean mask replaces the score rather than modifying it.
    // Masked positions therefore need neither a query read nor a key dot.
    let early_boolean = o.mask.as_ref().is_some_and(|mask| mask.boolean)
        && !o.exporter_bias
        && !o.empty_external_bias
        && o.padding.is_none();
    if packed {
        code.push_str("if (visible[lane] == 0) { result[lane] = negative_infinity; continue; }\n");
    } else if early_boolean {
        code.push_str(MASK_COORDINATES);
        code.push_str(MASK_BOOLEAN_EARLY);
    }
    code.push_str(SCORE_DOT);
    code.push_str(if o.bfloat { SCORE_BF16 } else { SCORE_FP32 });
    code.push_str(SCORE_DOT_END);
    if !o.split_scale {
        code.push_str("score *= args.score_scale;\n");
    }
    if o.softcap > 0.0 {
        code.push_str(SCORE_CAP);
    }
    if let Some(mask) = o.mask {
        inputs.push((c"mask", mask.tensor));
        if !packed && !early_boolean {
            code.push_str(MASK_COORDINATES);
            code.push_str("if (mk >= args.mask.Channels()) {\n");
            code.push_str(if o.exporter_bias {
                ADD_NEGATIVE_INFINITY
            } else {
                "score = negative_infinity;\n"
            });
            code.push_str(if mask.boolean {
                MASK_BOOLEAN_END
            } else {
                MASK_END
            });
        }
        code = specialize(
            code,
            &[
                ("mask_batches", mask.batches),
                ("mask_heads", mask.heads),
                ("scalar_mask", i32::from(mask.scalar)),
            ],
        );
    }
    if o.empty_external_bias {
        code.push_str(ADD_NEGATIVE_INFINITY);
    }
    if o.exporter_bias && o.right.is_some() {
        code.push_str("if (blocked) {\n");
        code.push_str(ADD_NEGATIVE_INFINITY);
        code.push_str("} else { score += 0.0f; }\n");
    }
    if let Some(padding) = o.padding {
        inputs.push((c"padding", padding.tensor));
        code.push_str(SCORE_PADDING);
        code = specialize(
            code,
            &[
                ("padding_mode", padding.mode),
                ("padding_words", padding.words),
            ],
        )
        .replace("args.padding_filter", &literal(padding.filter));
    }
    code.push_str(SCORE_END);
    code = specialize(
        code,
        &[
            ("head_group", h / kh),
            ("query_heads", o.query_heads),
            ("causal_offset", o.causal_offset),
            ("bounded", i32::from(o.right.is_some())),
            ("lookahead", o.right.unwrap_or(0)),
            ("window", o.window),
        ],
    )
    .replace(
        "ucl::Reinterpret<int, float>(args.masked_bits)",
        &literal(f32::NEG_INFINITY),
    )
    .replace(
        "ucl::Reinterpret<int, float>(args.blocked_bits)",
        &literal(if o.finite_causal_fill {
            -f32::MAX
        } else {
            f32::NEG_INFINITY
        }),
    )
    .replace(
        "args.root_scale",
        &literal(if o.split_scale { o.scale.sqrt() } else { 1.0 }),
    )
    .replace("args.score_scale", &literal(o.scale))
    .replace("args.softcap", &literal(o.softcap));
    if let Some(read) = read_key {
        code = code.replace("args.key.Read(kpos, key_head, d, 0)", &read);
    }
    builder.emit_attention(&inputs, [b, h, q, k], None, &code)
}
