//! Shared attention scores, row softmax, value reduction and cache assembly.

pub(super) mod stream;

use nxrt_ep_api::{EpError, Result};

use crate::region::builder::{Api, Builder, Value};

const CACHE_START: &str = r#"
MAIN_FUNCTION($0) {
  int token = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (token >= args.output.Width() || head >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int batch = head / args.heads;
  args.lengths::type entries = args.lengths.Read(0, 0, batch / 4, 0);
  int total = entries[batch % 4];
  int offset = total - args.current.Width();
  float4 result = args.output::zero_value;
  if (token >= offset && token < total) {
    result = args.current.Read(token - offset, head, slice, 0);
  }
"#;

const CACHE_PAST: &str = r#"
  if (token < offset) {
    result = args.past.Read(token, head, slice, 0);
  }
"#;

const CACHE_END: &str = r#"
  args.output.Write(result, token, head, slice, 0);
}
"#;

const SCORE_START: &str = r#"
MAIN_FUNCTION($0) {
  int qpos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (qpos >= args.output.Width() || head >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int batch = head / args.query_heads;
  int key_head = head / args.head_group;
  int causal_frontier = args.causal_offset;
  int valid = args.output.Channels();
"#;

const SCORE_LENGTHS: &str = r#"
  args.lengths::type entries = args.lengths.Read(0, 0, batch / 4, 0);
  valid = entries[batch % 4];
  causal_frontier = valid - args.output.Width();
"#;

const SCORE_BOUNDS: &str = r#"
  float negative_infinity = ucl::Reinterpret<int, float>(args.masked_bits);
  float4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int kpos = slice * 4 + lane;
    if (kpos < args.output.Channels()) {
      bool blocked = kpos >= valid || (args.bounded != 0 && kpos - qpos > causal_frontier + args.lookahead);
"#;

const SCORE_WINDOW: &str = r#"
      if (!blocked) {
        blocked = qpos + causal_frontier - kpos >= args.window;
      }
"#;

const SCORE_BLOCKED: &str = r#"
      if (blocked) {
        result[lane] = ucl::Reinterpret<int, float>(args.blocked_bits);
      } else {
"#;

const SCORE_DOT: &str = r#"
        float score = 0.0f;
        for (int d = 0; d < args.query.Slices(); ++d) {
"#;

const SCORE_BF16: &str = r#"
          float4 q = args.query.Read(qpos, head, d, 0);
          float4 k = args.key.Read(kpos, key_head, d, 0);
          for (int feature = 0; feature < min(4, args.query.Channels() - d * 4); ++feature) {
            uint qb = ucl::Reinterpret<float, uint>(q[feature]);
            uint kb = ucl::Reinterpret<float, uint>(k[feature]);
            uint qmag = qb & 0x7fffffffu;
            uint kmag = kb & 0x7fffffffu;
            bool q_small = qmag != 0u && qmag < 0x00800000u;
            bool k_small = kmag != 0u && kmag < 0x00800000u;
            if (q_small || k_small) {
              // Two finite subnormal FP32 inputs multiply below the FP32 range.
              if (!q_small || !k_small) {
                uint raw = q_small ? qb : kb;
                float other = q_small ? k[feature] : q[feature];
                uint fraction = raw & 0x007fffffu;
                uint exponent = 65u;
                while ((fraction & 0x00800000u) == 0u) {
                  fraction <<= 1u;
                  exponent -= 1u;
                }
                float widened = ucl::Reinterpret<uint, float>(
                    (raw & 0x80000000u) | (exponent << 23u) | (fraction & 0x007fffffu));
                score += (other * widened) * 5.42101086242752217e-20f;
              }
            } else {
              score += q[feature] * k[feature];
            }
          }
"#;

const SCORE_FP32: &str = r#"
          float4 q = args.query.Read(qpos, head, d, 0) * args.root_scale;
          float4 k = args.key.Read(kpos, key_head, d, 0) * args.root_scale;
          if (d * 4 + 3 < args.query.Channels()) {
            score += dot(q, k);
          } else {
            for (int feature = 0; feature < args.query.Channels() - d * 4; ++feature) {
              score += q[feature] * k[feature];
            }
          }
"#;

const SCORE_DOT_END: &str = r#"
        }
"#;

const SCORE_CAP: &str = r#"
        score = args.softcap * tanh(score / args.softcap);
"#;

const MASK_COORDINATES: &str = r#"
        int mb = batch;
        int mh = head % args.query_heads;
        int mq = qpos;
        int mk = kpos;
        if (args.mask_batches == 1) { mb = 0; }
        if (args.mask_heads == 1) { mh = 0; }
        if (args.mask.Width() == 1) { mq = 0; }
        if (args.scalar_mask != 0) { mk = 0; }
"#;

// A score slice covers four keys in one word. Decode their visibility
// once for both dot loops. A scalar broadcasts, a short vector zero-extends.
const MASK_PACKED: &str = r#"
  int4 visible = ucl::Init<int4>(0);
  int word = slice / 8;
  int mb = args.mask_batches == 1 ? 0 : batch;
  int mh = args.mask_heads == 1 ? 0 : head % args.query_heads;
  int mq = args.mask.Width() == 1 ? 0 : qpos;
  if (args.scalar_mask != 0) {
    visible = ucl::Init<int4>(args.mask.Read(mq, mb * args.mask_heads + mh, 0, 0).x);
  } else if (word < args.mask.Channels()) {
    int4 words = args.mask.Read(mq, mb * args.mask_heads + mh, word / 4, 0);
    uint bits = ucl::Reinterpret<int, uint>(words[word % 4]);
    int flags = ucl::Convert<int>((bits >> ucl::Convert<uint>((slice % 8) * 4)) & 15u);
    visible = ucl::Init<int4>(flags & 1, flags & 2, flags & 4, flags & 8);
  }
"#;

const MASK_BOOLEAN_EARLY: &str = r#"
        if (mk >= args.mask.Channels()) {
          result[lane] = negative_infinity;
          continue;
        }
        int4 visible = args.mask.Read(mq, mb * args.mask_heads + mh, mk / 4, 0);
        if (visible[mk % 4] == 0) {
          result[lane] = negative_infinity;
          continue;
        }
"#;

const MASK_BOOLEAN_END: &str = r#"
        } else {
          int4 visible = args.mask.Read(mq, mb * args.mask_heads + mh, mk / 4, 0);
          if (visible[mk % 4] == 0) score = negative_infinity;
        }
"#;

const MASK_END: &str = r#"
        } else {
          float4 bias = args.mask.Read(mq, mb * args.mask_heads + mh, mk / 4, 0);
          score += bias[mk % 4];
        }
"#;

const SCORE_PADDING: &str = r#"
        bool keep;
        if (args.padding_mode <= 2) {
          int limit = args.output.Channels();
          int start = 0;
          int end = 0;
          int batches = args.output.Height() / args.query_heads;
          for (int bound = 0; bound < args.padding_mode; ++bound) {
            int index = (batch + bound * batches) * args.padding_words;
            int4 words = args.padding.Read(0, 0, index / 4, 0);
            int lane = index % 4;
            int low = words[lane];
            int high = low < 0 ? -1 : 0;
            if (args.padding_words == 2) {
              high = words[lane + 1];
            }
            int clamped = 0;
            if (high >= 0) {
              clamped = high > 0 || low < 0 ? limit : min(low, limit);
            }
            if (bound == 0) {
              end = clamped;
            } else {
              start = clamped;
            }
          }
          keep = kpos >= start && kpos < end;
        } else {
          int row = args.padding_mode == 3 ? batch : batch * args.output.Width() + qpos;
          int index = (row * args.output.Channels() + kpos) * args.padding_words;
          int4 words = args.padding.Read(0, 0, index / 4, 0);
          int lane = index % 4;
          int low = words[lane];
          keep = low > 0;
          if (args.padding_words == 2) {
            int high = words[lane + 1];
            keep = high > 0 || (high == 0 && low != 0);
          }
        }
        if (!keep) score += args.padding_filter;
"#;

const SCORE_END: &str = r#"
        result[lane] = score;
      }
    }
  }
  args.output.Write(result, qpos, head, slice, 0);
}
"#;

const SOFTMAX_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      ucl::GetGlobalId<2>() != 0) return;
  float maximum = 0.0f;
  bool any = false;
  bool nonfinite = false;
  float nan_value = 0.0f;
"#;

const SOFTMAX_SINK: &str = r#"
  float sink_score = args.sink.Read(0, 0, y / 4, 0)[y % 4];
  uint sink_bits = ucl::Reinterpret<float, uint>(sink_score);
  nonfinite = (sink_bits & 0x7fffffffu) > 0x7f800000u;
  if (nonfinite) {
    nan_value = sink_score;
  } else if (sink_bits != 0xff800000u) {
    maximum = sink_score;
    any = true;
  }
"#;

const SOFTMAX_MAX: &str = r#"
  for (int slice = 0; slice < args.scores.Slices(); ++slice) {
    float4 scores = args.scores.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      if (slice * 4 + lane < args.scores.Channels()) {
        float score = scores[lane];
        uint bits = ucl::Reinterpret<float, uint>(score);
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
          nonfinite = true;
          nan_value = score;
        } else if (bits != 0xff800000u) {
          if (!any || score > maximum) { maximum = score; }
          any = true;
        }
      }
    }
  }
  bool maximum_infinite = ucl::Reinterpret<float, uint>(maximum) == 0x7f800000u;
"#;

const SOFTMAX_EXPORTER: &str = r#"
  if (maximum_infinite && !nonfinite) {
    nonfinite = true;
    nan_value = ucl::Reinterpret<int, float>(args.exporter_nan_bits);
  }
"#;

const SOFTMAX_TOTAL: &str = r#"
  float total = 0.0f;
  if (any && !nonfinite) {
"#;

const SOFTMAX_SINK_TOTAL: &str = r#"
    if (maximum_infinite) {
      if (sink_score == maximum) total = 1.0f;
    } else {
      total = exp(sink_score - maximum);
    }
"#;

const SOFTMAX_DENOMINATOR: &str = r#"
    for (int slice = 0; slice < args.scores.Slices(); ++slice) {
      float4 scores = args.scores.Read(x, y, slice, 0);
      for (int lane = 0; lane < 4; ++lane) {
        if (slice * 4 + lane < args.scores.Channels()) {
          if (maximum_infinite) {
            if (scores[lane] == maximum) { total += 1.0f; }
          } else {
            total += exp(scores[lane] - maximum);
          }
        }
      }
    }
  }
"#;

const SOFTMAX_PROBABILITIES: &str = r#"
  for (int slice = 0; slice < args.scores.Slices(); ++slice) {
    float4 result = args.output::zero_value;
    if (nonfinite) {
      result = ucl::Init<float4>(nan_value);
    } else if (total > 0.0f) {
      float4 scores = args.scores.Read(x, y, slice, 0);
      for (int lane = 0; lane < 4; ++lane) {
        if (slice * 4 + lane < args.scores.Channels()) {
          if (maximum_infinite) {
            if (scores[lane] == maximum) { result[lane] = 1.0f / total; }
          } else {
            result[lane] = exp(scores[lane] - maximum) / total;
          }
        }
      }
    }
"#;

const SOFTMAX_WRITE: &str = r#"
    args.output.Write(result, x, y, slice, 0);
  }
}
"#;

const VALUES_START: &str = r#"
MAIN_FUNCTION($0) {
  int qpos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (qpos >= args.output.Width() || head >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int value_head = head / args.head_group;
  float4 sum = args.output::zero_value;
"#;

const VALUES_PULLBACK: &str = r#"
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 grad = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width()) {
        float4 scaled = args.values.Read(token, value_head, slice, 0) * args.pullback_root;
        sum += grad[lane] * scaled;
      }
    }
  }
  sum *= args.pullback_root;
"#;

const VALUES_FP32: &str = r#"
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 prob = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width() && prob[lane] != 0.0f) {
        sum += prob[lane] * args.values.Read(token, value_head, slice, 0);
      }
    }
  }
"#;

const VALUES_SMALL: &str = r#"
  // Keep tiny BF16 weighted sums in a normal FP32 range. The storage
  // codecs preserve these bits, but denormal arithmetic may flush on the GPU.
  float4 small = args.output::zero_value;
"#;

const VALUES_BF16: &str = r#"
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 prob = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width() && prob[lane] != 0.0f) {
        float4 value = args.values.Read(token, value_head, slice, 0);
        uint weight_bits = ucl::Reinterpret<float, uint>(prob[lane]);
        uint weight_exp = (weight_bits >> 23u) & 255u;
        for (int feature = 0; feature < 4; ++feature) {
          uint bits = ucl::Reinterpret<float, uint>(value[feature]);
          uint exponent = (bits >> 23u) & 255u;
          if (weight_exp != 0u && weight_exp != 255u && exponent != 255u &&
              exponent + weight_exp < 160u) {
            uint magnitude = bits & 0x7fffffffu;
            if (magnitude != 0u) {
              uint sign = bits & 0x80000000u;
              uint fraction = bits & 0x007fffffu;
              uint widened_exponent = exponent + 64u;
              if (exponent == 0u) {
                widened_exponent = 65u;
                while ((fraction & 0x00800000u) == 0u) {
                  fraction <<= 1u;
                  widened_exponent -= 1u;
                }
              }
              float widened = ucl::Reinterpret<uint, float>(
                  sign | (widened_exponent << 23u) | (fraction & 0x007fffffu));
              small[feature] += prob[lane] * widened;
            }
          } else {
            sum[feature] += prob[lane] * value[feature];
          }
        }
      }
    }
  }
  for (int feature = 0; feature < 4; ++feature) {
    uint bits = ucl::Reinterpret<float, uint>(small[feature]);
    uint sign = bits & 0x80000000u;
    uint exponent = (bits >> 23u) & 255u;
    uint fraction = bits & 0x007fffffu;
    if (exponent > 64u) {
      uint restored = sign | ((exponent - 64u) << 23u) | fraction;
      sum[feature] += ucl::Reinterpret<uint, float>(restored);
    } else if (exponent >= 57u && sum[feature] == 0.0f) {
      // Encode the BF16 subnormal directly, including ties-to-even.
      uint shift = 81u - exponent;
      uint significand = fraction | 0x00800000u;
      uint midpoint = 1u << (shift - 1u);
      uint truncated = significand >> shift;
      uint remainder = significand & ((1u << shift) - 1u);
      if (remainder > midpoint || (remainder == midpoint && (truncated & 1u) != 0u)) {
        truncated += 1u;
      }
      sum[feature] = ucl::Reinterpret<uint, float>(sign | (truncated << 16u));
    }
  }
"#;

const VALUES_END: &str = r#"
  args.output.Write(sum, qpos, head, slice, 0);
}
"#;

// Both builders send the same validated attention shaders to ML Drift.
pub(crate) trait AttentionBuilder {
    type Port;
    fn shape(port: &Self::Port) -> [i32; 4];
    fn emit_attention(
        &mut self,
        inputs: &[(&std::ffi::CStr, Self::Port)],
        output: [i32; 4],
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Self::Port>;
}

impl AttentionBuilder for Builder<'_> {
    type Port = Value;

    fn shape(port: &Value) -> [i32; 4] {
        port.shape()
    }

    fn emit_attention(
        &mut self,
        inputs: &[(&std::ffi::CStr, Value)],
        output: [i32; 4],
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Value> {
        self.named_shader_grid(inputs, output, grid, source)
    }
}

impl AttentionBuilder for crate::drift::builder::Builder {
    type Port = crate::drift::builder::Value;

    fn shape(port: &Self::Port) -> [i32; 4] {
        port.shape()
    }

    fn emit_attention(
        &mut self,
        inputs: &[(&std::ffi::CStr, Self::Port)],
        output: [i32; 4],
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Self::Port> {
        use crate::drift::builder::{Scalar, Tensor};
        let inputs = inputs
            .iter()
            .map(|(name, port)| (*name, port))
            .collect::<Vec<_>>();
        let output = Tensor::new(output, Scalar::F32)?;
        // SAFETY: the only callers below generate the in-tree attention shaders.
        // The graph caller supplies the same verified Q/K/V and mask shapes.
        let mut ports = unsafe {
            self.shader(
                source,
                &inputs,
                &[(c"output", output)],
                grid.map(|grid| grid.map(|n| n as u32)),
                None,
            )?
        };
        Ok(ports.remove(0))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Padding<V = Value> {
    pub tensor: V,
    pub mode: i32,
    pub words: i32,
    pub filter: f32,
}

pub(crate) struct Bias<V = Value> {
    pub tensor: V,
    pub batches: i32,
    pub heads: i32,
    pub scalar: bool,
    pub boolean: bool,
}

pub(crate) struct ScoreOptions<V = Value> {
    pub query_heads: i32,
    pub lengths: Option<V>,
    pub mask: Option<Bias<V>>,
    pub right: Option<i32>,
    pub causal_offset: i32,
    pub scale: f32,
    pub softcap: f32,
    pub split_scale: bool,
    pub window: i32,
    pub padding: Option<Padding<V>>,
    pub finite_causal_fill: bool,
    pub bfloat: bool,
    pub exporter_bias: bool,
    pub empty_external_bias: bool,
}

fn literal(value: f32) -> String {
    format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", value.to_bits())
}

fn specialize(mut code: String, constants: &[(&str, i32)]) -> String {
    for &(name, value) in constants {
        code = code.replace(&format!("args.{name}"), &value.to_string());
    }
    code
}

pub(crate) fn scores<B: AttentionBuilder>(
    builder: &mut B,
    query: B::Port,
    key: B::Port,
    o: ScoreOptions<B::Port>,
) -> Result<B::Port> {
    scores_with_cache(builder, query, key, o, CacheLayout::Dense, None, None)
}

fn flat_cache_read(
    tensor: &str,
    row: &str,
    slice: &str,
    channels: i32,
    storage: super::FlatCache,
) -> String {
    match storage {
        super::FlatCache::Float32 => {
            format!(
                "args.{tensor}.Read(0, 0, ({row}) * {} + {slice}, 0)",
                channels / 4
            )
        }
        super::FlatCache::PackedF16 => {
            let words = format!(
                "args.{tensor}.Read(0, 0, ({row}) * {} + {slice} / 2, 0)",
                channels / 8
            );
            format!(
                "ucl::Convert<float4>(ucl::Reinterpret<int2, half4>((({slice} & 1) == 0) ? {words}.xy : {words}.zw))"
            )
        }
        super::FlatCache::PackedF8E4M3 => {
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
pub(super) enum CacheLayout<P> {
    Dense,
    Indexed {
        table: P,
        pages: super::indexed::Pages,
        batches: i32,
        kv_heads: i32,
        width: i32,
    },
    Flat([i32; 4], super::FlatCache),
    Append {
        prefix: P,
        tokens: i32,
    },
}

impl<P> From<Option<([i32; 4], super::FlatCache)>> for CacheLayout<P> {
    fn from(layout: Option<([i32; 4], super::FlatCache)>) -> Self {
        layout.map_or(Self::Dense, |(shape, kind)| Self::Flat(shape, kind))
    }
}

// Drift stores channel slices ahead of spatial rows. A flat port keeps
// the caller's [page, token, head, vector] order and permits direct upload.
// An incomplete vector needs Drift's per-row padding instead. Decide
// separately for K and V, which can have different head widths.
fn indexed_shape(pages: super::indexed::Pages, heads: i32, width: i32) -> [i32; 4] {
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
fn indexed_read(
    pages: super::indexed::Pages,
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
        flat_cache_read(tensor, &physical, slice, width, super::FlatCache::Float32)
    } else {
        format!("args.{tensor}.Read({row}, {page}, {slice}, 0)")
    }
}

impl<P> CacheLayout<P> {
    fn append(prefix: P, shape: [i32; 4], heads: i32, tokens: i32, width: i32) -> Option<Self> {
        let words = heads.checked_mul(tokens)?.checked_mul(width)?;
        (width % 4 == 0 && shape == [1, 1, 1, words]).then_some(Self::Append { prefix, tokens })
    }

    fn bind(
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
                ("prefix", tokens, super::FlatCache::Float32)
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

pub(super) fn flat_prefix(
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
    use super::indexed::{MaskStorage, Pages};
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
fn read_bounds([b, h, q, _]: [i32; 4], heads: i32) -> String {
    let batch = if b == 1 { "0" } else { "batch" };
    let head = if h == 1 {
        "0".to_owned()
    } else {
        format!("head % {heads}")
    };
    let row = if q == 1 { "0" } else { "qpos" };
    format!("args.limits.Read({row}, {batch} * {h} + {head}, 0, 0)")
}

pub(super) fn scores_with_cache<B: AttentionBuilder>(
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
    use super::indexed::MaskStorage;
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
fn kv_heads_per_tile(heads: i32, kv_heads: i32, queries: i32, keys: i32) -> i32 {
    let per_group = i64::from(heads / kv_heads) * i64::from(queries) * i64::from(keys);
    ((1_i64 << 28) / per_group).clamp(1, i64::from(kv_heads)) as i32
}

#[test]
fn score_tiles_keep_complete_query_groups() {
    assert_eq!(kv_heads_per_tile(8, 4, 1024, 1024), 4);
    assert_eq!(kv_heads_per_tile(128, 64, 2560, 2560), 20);
    assert_eq!(kv_heads_per_tile(64, 2, 4096, 4096), 1);
}

pub(super) fn dense_row_attention(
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

fn dense_score_grid(heads: u32, queries: u32, keys: u32) -> [u32; 3] {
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
fn dense_row_tile(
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

/// Bind the physical query and its shader coordinates together. An elided
/// reshape can expose heads along width only for a single batch and token.
fn decode_query(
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

fn decode_read(
    tensor: &str,
    lane: &str,
    channels: i32,
    keys: i32,
    flat: Option<([i32; 4], super::FlatCache)>,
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
    use super::FlatCache;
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

/// Single-query attention with scores and probabilities in workgroup storage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    mask: crate::drift::builder::Value,
    scale: f32,
    mask_limit: Option<crate::drift::builder::Value>,
    flat_key: Option<([i32; 4], super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, q, depth] = query.shape();
    let (query_port, read_query) = decode_query(query)?;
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
  threadgroup int eff_blocks;
  threadgroup int used_keys;
  threadgroup int tg_any;
  threadgroup int tg_nf;

  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice / 32;
  int lane = slice % 32;
  int value_head = y / {head_group};
  int active_blocks = {active};

{q_sh_load}  // Phase 0: find the tight upper bound of visible blocks in parallel.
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
    eff_blocks = eb;
    used_keys = 0;
    tg_any = 0;
    tg_nf = 0;
    tg_max = 0.0f;
    tg_total = 0.0f;
    tg_nan = 0.0f;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  int effective_keys = eff_blocks * 4;
  // Phase 1: one 32-lane simdgroup per active token reduces Q.K along d.
  for (int token = sg; token < effective_keys; token += {num_sg}) {{
    int4 visible = args.mask.Read(0, 0, token >> 2, 0);
    if (visible[token & 3] != 0) {{
      float partial = 0.0f;
      for (int d = lane; d < {d_slices}; d += 32) {{
        float4 q = {load_q};
        float4 k = {read_key} * {root_scale};
        partial += dot(q, k);
      }}
      float score = ucl::SubGroupReduceAdd(partial);
      if (lane == 0) prob_scalars[token] = score;
    }} else {{
      if (lane == 0) prob_scalars[token] = {negative_infinity};
    }}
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
  args.output.Write(sum, 0, y, slice, 0);
}}
"#
    );
    let output = Tensor::new([b, heads, q, width], Scalar::F32)?;
    // One workgroup owns one head, and each active lane writes one output slice.
    let mut inputs = vec![
        (c"query", &query_port),
        (c"key", &key),
        (c"mask", &mask),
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
            Some([wg_threads as u32, heads as u32, 1]),
            Some([wg_threads as u32, 1, 1]),
        )?
    };
    Ok(outputs[0].clone())
}

/// 2-dispatch Split-K FlashDecoding with online softmax for long-context
/// single-query attention (`keys > 256`). Uses O(1) threadgroup SRAM
/// regardless of context length and fans out across `(heads * splits)`
/// workgroups to saturate wide GPUs while skipping masked 16-token tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode_split_k(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    mask: crate::drift::builder::Value,
    scale: f32,
    mask_limit: Option<crate::drift::builder::Value>,
    flat_key: Option<([i32; 4], super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::FlatCache)>,
    tail: Option<(crate::drift::builder::Value, crate::drift::builder::Value)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, heads, q, depth] = query.shape();
    let (query_port, read_query) = decode_query(query)?;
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
        .any(|(_, storage)| storage != super::FlatCache::Float32);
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
    args.partial_out.Write(acc, split_id, y, vl, 0);
  }}"#
        )
    } else {
        format!(
            r#"
  if (vl < {v_slices}) {{
    args.partial_out.Write(acc, split_id, y, vl, 0);
  }}"#
        )
    };

    let split_source = format!(
        r#"
MAIN_FUNCTION($0) {{
{q_sh_decl}{v_merge_decl}  threadgroup float tile_scores[16];
  int y = ucl::GetGlobalId<1>();
  int split_id = ucl::GetGroupId<0>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice >> 5;
  int lane = slice & 31;
  int vg = slice / {v_group_size};
  int vl = slice % {v_group_size};
  int value_head = y / {head_group};

  int active_blocks = {active_expr};
  int blocks_per_split = (active_blocks + {splits} - 1) / {splits};
  int b_start = split_id * blocks_per_split;
  int b_end = min(b_start + blocks_per_split, active_blocks);
  int t_start = b_start * 4;
  int t_end = b_end * 4;

  if (t_start >= t_end) {{
    if (vg == 0 && vl < {v_slices}) {{
      float4 zero_v = ucl::Init<float4>(0.0f);
      args.partial_out.Write(zero_v, split_id, y, vl, 0);
    }}
    if (slice == 0) {{
      float4 empty_ml = float4({negative_infinity}, 0.0f, 0.0f, 0.0f);
      args.partial_ml.Write(empty_ml, split_id, y, 0, 0);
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
      int4 visible = args.mask.Read(0, 0, token >> 2, 0);
      if (visible[token & 3] != 0) {{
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

    // Each SIMD group sees the same tile. Load and exponentiate one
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
      float weight = bits == 0xff800000u ? 0.0f : (m_new_inf ? (sc == m_new ? 1.0f : 0.0f) : exp(sc - m_new));
      float tile_sum = 0.0f;
      for (int ti = 0; ti < tile_len; ++ti) {{
        tile_sum += simd_shuffle(weight, ushort(ti));
      }}
      for (int ti = vg; ti < tile_len; ti += {v_groups}) {{
        float w = simd_shuffle(weight, ushort(ti));
        if (vl < {v_slices} && w != 0.0f) {{
          int token = t0 + ti;
          acc = fma(float4(w), {read_value}, acc);
        }}
      }}
      l_cur = l_cur * scale_old + tile_sum;
      m_cur = m_new;
      any_cur = 1;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
{v_merge_code}
  if (slice == 0) {{
    float4 ml = float4(m_cur, l_cur, has_nan != 0 ? nan_val : (any_cur != 0 ? 1.0f : 0.0f), has_nan != 0 ? 1.0f : 0.0f);
    args.partial_ml.Write(ml, split_id, y, 0, 0);
  }}
}}
"#
    );

    let partial_out_desc = Tensor::new([1, heads, splits as i32, width], Scalar::F32)?;
    let partial_ml_desc = Tensor::new([1, heads, splits as i32, 4], Scalar::F32)?;
    let mut split_inputs = vec![
        (c"query", &query_port),
        (c"key", &key),
        (c"mask", &mask),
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
            Some([(wg_threads * splits) as u32, heads as u32, 1]),
            Some([wg_threads as u32, 1, 1]),
        )?
    };
    let partial_out = &split_outputs[0];
    let partial_ml = &split_outputs[1];

    let reduce_source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int vl = ucl::GetLocalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (vl >= {v_slices}) return;

  float m_global = {negative_infinity};
  int any_valid = 0;
  int any_nan = 0;
  float nan_val = 0.0f;
  for (int sp = 0; sp < {splits}; ++sp) {{
    float4 ml = args.partial_ml.Read(sp, y, 0, 0);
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
    args.output.Write(nan_out, 0, y, vl, 0);
    return;
  }}
  if (any_valid == 0) {{
    float4 zero_out = ucl::Init<float4>(0.0f);
    args.output.Write(zero_out, 0, y, vl, 0);
    return;
  }}
  bool m_inf = ucl::Reinterpret<float, uint>(m_global) == 0x7f800000u;
  float l_tot = 0.0f;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int sp = 0; sp < {splits}; ++sp) {{
    float4 ml = args.partial_ml.Read(sp, y, 0, 0);
    if (ml.z != 0.0f) {{
      float sc = m_inf ? (ml.x == m_global ? 1.0f : 0.0f) : exp(ml.x - m_global);
      l_tot += ml.y * sc;
      if (sc != 0.0f) {{
        sum = fma(float4(sc), args.partial_out.Read(sp, y, vl, 0), sum);
      }}
    }}
  }}
  float4 out = l_tot > 0.0f ? (sum / l_tot) : ucl::Init<float4>(0.0f);
  args.output.Write(out, 0, y, vl, 0);
}}
"#
    );
    let output = Tensor::new([b, heads, q, width], Scalar::F32)?;
    let reduced = unsafe {
        builder.shader(
            &reduce_source,
            &[(c"partial_out", partial_out), (c"partial_ml", partial_ml)],
            &[(c"output", output)],
            Some([v_group_size as u32, heads as u32, 1]),
            Some([v_group_size as u32, 1, 1]),
        )?
    };
    Ok(reduced[0].clone())
}

// A dense BHWC port normally strides over every key between consecutive
// channel slices. For paired queries spanning at least one full SIMD stripe,
// put the four FP32 lanes read together on the last axis. Neighboring lanes
// then read adjacent vectors. The logical order stays [kv_head, key, channel].
fn dense_prefill_layout(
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
fn pair_dense_queries(queries: i32, keys: i32, depth: i32, vd: i32) -> bool {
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
    flat_key: Option<([i32; 4], super::FlatCache)>,
    flat_value: Option<([i32; 4], super::FlatCache)>,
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
        (Some((_, super::FlatCache::PackedF16)), Some((_, super::FlatCache::PackedF16)))
            if keys % 32 == 0 =>
        {
            Some(M4KvSource::PackedF16)
        }
        (Some((_, super::FlatCache::PackedF8E4M3)), Some((_, super::FlatCache::PackedF8E4M3)))
            if keys % 32 == 0 =>
        {
            Some(M4KvSource::PackedF8E4M3)
        }
        (None, None) if allow_m4_dense_f32 => Some(M4KvSource::DenseF32),
        _ => None,
    };
    if window <= 0
        && let Some(m4_source) = m4_source
        && builder.supports_tensor_ops()?
        && m4_source.supports_prefill(queries, keys, depth, vd)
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
    let read = |name: &str, width, cache: Option<([i32; 4], super::FlatCache)>| match cache {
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
enum M4KvSource {
    PackedF16,
    PackedF8E4M3,
    DenseF32,
}

impl M4KvSource {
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
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [_, heads, queries, _] = query.shape();
    let d_slices = depth / 4;
    let v_slices = vd / 4;
    let sq_floats = (16 * depth) / 2;
    let ss_offset = sq_floats;
    let sp_offset = ss_offset + 16 * 32;
    let skv_offset = sp_offset + (16 * 32) / 2;
    let staged_kv = !matches!(kv_source, M4KvSource::PackedF16);
    let main_floats = if staged_kv {
        skv_offset + (32 * depth.max(vd)) / 2
    } else {
        skv_offset
    };
    // A 16 x 512 float output occupies the full 32 KiB. Retire the row
    // factors and SIMD flags before reusing their space for the final store.
    let slab_floats = (main_floats + 16 + 4 + 4).max(16 * vd);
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

/// Split-K single-query sparse-indexed decode attention reading only the
/// deduplicated ascending key indices `unique_keys[0..counts[0].x]`, bypassing
/// any O(ctx) boolean visibility mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_softmax_value_decode_sparse_indexed(
    builder: &mut crate::drift::builder::Builder,
    query: crate::drift::builder::Value,
    key: crate::drift::builder::Value,
    unique_keys: crate::drift::builder::Value,
    counts: crate::drift::builder::Value,
    scale: f32,
    flat_key: Option<([i32; 4], super::FlatCache)>,
    value: crate::drift::builder::Value,
    flat_value: Option<([i32; 4], super::FlatCache)>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [_, heads, _, depth] = query.shape();
    let (query_port, read_query) = decode_query(query)?;
    let [_, kh, keys, width] = flat_value.map_or_else(|| value.shape(), |(shape, _)| shape);
    let root_scale = literal(scale.sqrt());
    let negative_infinity = literal(f32::NEG_INFINITY);
    let read_key = decode_read("key", "d", depth, keys, flat_key);
    let read_value = decode_read("values", "vl", width, keys, flat_value);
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
    let splits: usize = 16;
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
  if (vg == 1 && vl < {v_slices}) v_merge[vl] = acc;
  ucl::SyncThreads<WorkGroup, Local>();
  if (vg == 0 && vl < {v_slices}) {{
    float4 merged = acc + v_merge[vl];
    args.partial_out.Write(merged, split_id, y, vl, 0);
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
    args.partial_out.Write(acc, split_id, y, vl, 0);
  }}"#
        )
    } else {
        format!(
            r#"
  if (vl < {v_slices}) {{
    args.partial_out.Write(acc, split_id, y, vl, 0);
  }}"#
        )
    };

    let split_source = format!(
        r#"
MAIN_FUNCTION($0) {{
{q_sh_decl}{v_merge_decl}  threadgroup float tile_scores[16];
  threadgroup int tile_tokens[16];
  int y = ucl::GetGlobalId<1>();
  int split_id = ucl::GetGroupId<0>();
  int slice = ucl::GetLocalId<0>();
  int sg = slice >> 5;
  int lane = slice & 31;
  int vg = slice / {v_group_size};
  int vl = slice % {v_group_size};
  int value_head = y / {head_group};

  int n_keys = args.counts.Read(0, 0, 0, 0).x;
  int per_split = (n_keys + {splits} - 1) / {splits};
  int u_start = split_id * per_split;
  int u_end = min(u_start + per_split, n_keys);

  if (u_start >= u_end) {{
    if (vg == 0 && vl < {v_slices}) {{
      args.partial_out.Write(ucl::Init<float4>(0.0f), split_id, y, vl, 0);
    }}
    if (slice == 0) {{
      args.partial_ml.Write(float4({negative_infinity}, 0.0f, 0.0f, 0.0f), split_id, y, 0, 0);
    }}
    return;
  }}

{q_sh_load}  float4 acc = ucl::Init<float4>(0.0f);
  float m_cur = {negative_infinity};
  float l_cur = 0.0f;
  int any_cur = 0;
  int has_nan = 0;
  float nan_val = 0.0f;

  for (int u0 = u_start; u0 < u_end; u0 += 16) {{
    int tile_len = min(16, u_end - u0);
    if (slice < tile_len) {{
      int u = u0 + slice;
      tile_tokens[slice] = args.unique_keys.Read(0, 0, u >> 2)[u & 3];
    }}
    ucl::SyncThreads<WorkGroup, Local>();

    for (int ti = sg; ti < tile_len; ti += {num_sg}) {{
      int token = tile_tokens[ti];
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

    float m_tile = {negative_infinity};
    int tile_any = 0;
    for (int ti = 0; ti < tile_len; ++ti) {{
      float sc = tile_scores[ti];
      uint bits = ucl::Reinterpret<float, uint>(sc);
      if ((bits & 0x7fffffffu) > 0x7f800000u) {{
        has_nan = 1;
        nan_val = sc;
        break;
      }}
      if (bits != 0xff800000u) {{
        if (!tile_any || sc > m_tile) m_tile = sc;
        tile_any = 1;
      }}
    }}
    if (has_nan != 0) break;
    if (tile_any != 0) {{
      float m_new = any_cur != 0 ? max(m_cur, m_tile) : m_tile;
      bool m_new_inf = ucl::Reinterpret<float, uint>(m_new) == 0x7f800000u;
      float scale_old = any_cur == 0 ? 0.0f : (m_new_inf ? (m_cur == m_new ? 1.0f : 0.0f) : exp(m_cur - m_new));
      acc *= scale_old;
      float tile_sum = 0.0f;
      for (int ti = 0; ti < tile_len; ++ti) {{
        float sc = tile_scores[ti];
        uint bits = ucl::Reinterpret<float, uint>(sc);
        if (bits != 0xff800000u) {{
          tile_sum += m_new_inf ? (sc == m_new ? 1.0f : 0.0f) : exp(sc - m_new);
        }}
      }}
      if (vl < {v_slices}) {{
        for (int ti = vg; ti < tile_len; ti += {v_groups}) {{
          float sc = tile_scores[ti];
          uint bits = ucl::Reinterpret<float, uint>(sc);
          if (bits != 0xff800000u) {{
            float w = m_new_inf ? (sc == m_new ? 1.0f : 0.0f) : exp(sc - m_new);
            if (w != 0.0f) {{
              int token = tile_tokens[ti];
              acc = fma(float4(w), {read_value}, acc);
            }}
          }}
        }}
      }}
      l_cur = l_cur * scale_old + tile_sum;
      m_cur = m_new;
      any_cur = 1;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
{v_merge_code}
  if (slice == 0) {{
    float4 ml = float4(m_cur, l_cur, has_nan != 0 ? nan_val : (any_cur != 0 ? 1.0f : 0.0f), has_nan != 0 ? 1.0f : 0.0f);
    args.partial_ml.Write(ml, split_id, y, 0, 0);
  }}
}}
"#
    );

    let partial_out_desc = Tensor::new([1, heads, splits as i32, width], Scalar::F32)?;
    let partial_ml_desc = Tensor::new([1, heads, splits as i32, 4], Scalar::F32)?;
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
            Some([(wg_threads * splits) as u32, heads as u32, 1]),
            Some([wg_threads as u32, 1, 1]),
        )?
    };
    let partial_out = &split_outputs[0];
    let partial_ml = &split_outputs[1];

    let reduce_source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int vl = ucl::GetLocalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (vl >= {v_slices}) return;

  float m_global = {negative_infinity};
  int any_valid = 0;
  int any_nan = 0;
  float nan_val = 0.0f;
  for (int sp = 0; sp < {splits}; ++sp) {{
    float4 ml = args.partial_ml.Read(sp, y, 0, 0);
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
  float4 out_val = ucl::Init<float4>(0.0f);
  if (any_nan != 0) {{
    out_val = ucl::Init<float4>(nan_val);
  }} else if (any_valid != 0) {{
    bool m_global_inf = ucl::Reinterpret<float, uint>(m_global) == 0x7f800000u;
    float l_global = 0.0f;
    for (int sp = 0; sp < {splits}; ++sp) {{
      float4 ml = args.partial_ml.Read(sp, y, 0, 0);
      if (ml.z != 0.0f) {{
        float w = m_global_inf ? (ml.x == m_global ? 1.0f : 0.0f) : exp(ml.x - m_global);
        l_global += ml.y * w;
        if (w != 0.0f) {{
          out_val = fma(float4(w), args.partial_out.Read(sp, y, vl, 0), out_val);
        }}
      }}
    }}
    out_val /= l_global;
  }}
  args.output.Write(out_val, 0, y, vl, 0);
}}
"#
    );
    let reduce_out = unsafe {
        builder.shader(
            &reduce_source,
            &[(c"partial_out", partial_out), (c"partial_ml", partial_ml)],
            &[(c"output", Tensor::new([1, heads, 1, width], Scalar::F32)?)],
            Some([v_group_size as u32, heads as u32, 1]),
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
    flat_key: Option<([i32; 4], super::FlatCache)>,
    flat_value: Option<([i32; 4], super::FlatCache)>,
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
            super::FlatCache::PackedF16 | super::FlatCache::PackedF8E4M3
        )
    {
        let fp8 = kf == super::FlatCache::PackedF8E4M3;
        let sq_floats = (16 * depth) / 2;
        let ss_offset = sq_floats;
        let sp_offset = ss_offset + 16 * 32;
        let skv_offset = sp_offset + (16 * 32) / 2;
        let main_floats = skv_offset + (32 * depth.max(vd)) / 2;
        let slab_floats = main_floats.max(16 * vd);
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

pub(crate) fn values<B: AttentionBuilder>(
    builder: &mut B,
    probabilities: B::Port,
    value: B::Port,
    bfloat: bool,
    pullback_root: Option<f32>,
) -> Result<B::Port> {
    values_with_bound(
        builder,
        probabilities,
        value,
        bfloat,
        pullback_root,
        false,
        CacheLayout::Dense,
    )
}

pub(super) fn values_with_bound<B: AttentionBuilder>(
    builder: &mut B,
    probabilities: B::Port,
    value: B::Port,
    bfloat: bool,
    pullback_root: Option<f32>,
    bound: bool,
    layout: CacheLayout<B::Port>,
) -> Result<B::Port> {
    let [b, heads, q, _] = B::shape(&probabilities);
    let physical = B::shape(&value);
    let mut inputs = vec![(c"probabilities", probabilities), (c"values", value)];
    let ([_, kh, keys, width], read_value) = layout.bind(
        physical,
        &mut inputs,
        ["values", "token", "value_head", "slice"],
    );
    let mut parts = vec![VALUES_START];
    if pullback_root.is_some() {
        parts.push(VALUES_PULLBACK);
    } else if bfloat {
        parts.extend([VALUES_SMALL, VALUES_BF16]);
    } else {
        parts.push(VALUES_FP32);
    }
    parts.push(VALUES_END);
    let code = parts
        .concat()
        .replace("args.head_group", &(heads / kh).to_string())
        .replace("args.pullback_root", &literal(pullback_root.unwrap_or(1.0)));
    let code = if bound {
        code.replace(
            "  for (int block = 0; block < args.probabilities.Slices(); ++block) {",
            "  int used_blocks = ucl::Convert<int>(args.probabilities.Read(qpos, head, args.probabilities.Slices() - 1, 0).x);\n  for (int block = 0; block < used_blocks; ++block) {",
        )
    } else {
        code
    };
    let code = if let Some(read) = read_value {
        code.replace("args.values.Width()", &keys.to_string())
            .replace("args.values.Read(token, value_head, slice, 0)", &read)
    } else {
        code
    };
    builder.emit_attention(&inputs, [b, heads, q, width], None, &code)
}

pub(crate) fn cache(
    builder: &mut Builder<'_>,
    current: Value,
    past: Option<Value>,
    lengths: Value,
    capacity: i32,
    heads: i32,
) -> Result<Value> {
    let mut inputs = vec![(c"current", current), (c"lengths", lengths)];
    if let Some(past) = past {
        inputs.push((c"past", past));
    }
    let [_, batch_heads, _, width] = current.shape();
    let shader = [
        CACHE_START,
        if past.is_some() { CACHE_PAST } else { "" },
        CACHE_END,
    ]
    .concat()
    .replace("args.heads", &heads.to_string());
    builder.named_shader(inputs, [1, batch_heads, capacity, width], &shader)
}

pub(crate) fn transpose_sequence(
    builder: &mut Builder<'_>,
    value: Value,
    batch: i32,
    seq: i32,
    heads: i32,
    channels: i32,
) -> Result<Value> {
    let split = builder.reshape(value, [batch, seq, heads, channels])?;
    let transposed = builder.transpose(split, [0, 2, 1, 3], [batch, heads, seq, channels])?;
    builder.reshape(transposed, [1, batch * heads, seq, channels])
}

pub(crate) fn copy(builder: &mut Builder<'_>, value: Value) -> Result<Value> {
    builder.named_shader([(c"src", value)], value.shape(), COPY)
}

pub(crate) fn compile(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
) -> Result<crate::drift::HostExecutable> {
    compile_with_pages(api, d, mask_shape, None)
}

pub(super) fn compile_with_pages(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
    pages: Option<super::indexed::Pages>,
) -> Result<crate::drift::HostExecutable> {
    let [
        batch,
        qh,
        kh,
        queries,
        keys,
        past,
        depth,
        value_depth,
        flags,
        scale,
        softcap,
        scalar,
        capacity,
        window,
        lookahead,
        _,
    ] = d;
    let right = (flags & 1 != 0).then_some(lookahead);
    let present = flags & 2 != 0;
    let sequence_first = flags & 4 != 0;
    let external = flags & 8 != 0;
    let contrib = flags & 16 != 0;
    let packed = flags & 32 != 0;
    // Fast single-dispatch FlashAttention-2 (and Metal 4 Neural Accelerator
    // `matmul2d`) for standalone unmasked Attention nodes without O(S^2) score
    // matrix DRAM materialization.
    let total_keys = keys + past;
    if pages.is_none()
        && api.supports_subgroup()
        && !contrib
        && !external
        && !packed
        && mask_shape.is_none()
        && batch == 1
        && queries >= 4
        && window <= 0
        && f32::from_bits(softcap as u32) == 0.0
        && scalar == 0
        && depth % 4 == 0
        && (4..=512).contains(&depth)
        && value_depth % 4 == 0
        && (4..=512).contains(&value_depth)
        && total_keys > 0
    {
        use crate::drift::builder::{Scalar, Tensor};
        let device = crate::drift::Device::open_device(api.primitive().clone(), 0)?;
        let mut gbuilder = device.builder()?;
        let allow_m4_dense_f32 = std::env::var_os("NXRT_DRIFT_FP16_ATTENTION").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        let use_m4_flash = allow_m4_dense_f32
            && gbuilder.supports_tensor_ops()?
            && M4KvSource::DenseF32.supports_prefill(queries, total_keys, depth, value_depth);
        let use_long_seq_flash = i64::from(queries) * i64::from(total_keys) >= 2_000_000;
        if (use_m4_flash || use_long_seq_flash) && gbuilder.supports_x_workgroup(128)? {
            let bind_g = |b: &mut crate::drift::builder::Builder, heads, seq, channels| {
                if sequence_first && seq > 1 && heads > 1 {
                    let input = b.input(Tensor::new([1, seq, heads, channels], Scalar::F32)?)?;
                    let transposed = b.transpose(&input, [0, 2, 1, 3])?;
                    b.reshape(&transposed, [1, heads, seq, channels])
                } else {
                    b.input(Tensor::new([1, heads, seq, channels], Scalar::F32)?)
                }
            };
            let q = bind_g(&mut gbuilder, qh, queries, depth)?;
            let mut k = bind_g(&mut gbuilder, kh, keys, depth)?;
            let mut v = bind_g(&mut gbuilder, kh, keys, value_depth)?;
            if past > 0 {
                let past_k = gbuilder.input(Tensor::new([1, kh, past, depth], Scalar::F32)?)?;
                let past_v =
                    gbuilder.input(Tensor::new([1, kh, past, value_depth], Scalar::F32)?)?;
                k = gbuilder.concat(&[past_k, k], 2)?;
                v = gbuilder.concat(&[past_v, v], 2)?;
            }
            let mut out = score_softmax_value_prefill(
                &mut gbuilder,
                q,
                k.clone(),
                v.clone(),
                None,
                right.is_some(),
                past + lookahead,
                window,
                f32::from_bits(scale as u32),
                None,
                None,
            )?;
            if sequence_first && queries > 1 && qh > 1 {
                let transposed = gbuilder.transpose(&out, [0, 2, 1, 3])?;
                out = gbuilder.reshape(&transposed, [1, queries, qh, value_depth])?;
            }
            if present {
                if past == 0 {
                    let copy_val =
                        |b: &mut crate::drift::builder::Builder,
                         src: &crate::drift::builder::Value| {
                            let desc = Tensor::new(src.shape(), Scalar::F32)?;
                            // SAFETY: COPY reads and writes within the validated shape of `src`.
                            let outs = unsafe {
                                b.shader(COPY, &[(c"src", src)], &[(c"output", desc)], None, None)?
                            };
                            Ok::<_, EpError>(outs[0].clone())
                        };
                    k = copy_val(&mut gbuilder, &k)?;
                    v = copy_val(&mut gbuilder, &v)?;
                }
                return gbuilder.compile_host(&[out, k, v]);
            }
            return gbuilder.compile_host(&[out]);
        }
    }
    let mut builder = Builder::new(api)?;
    let bind = |builder: &mut Builder<'_>, heads, seq, channels| {
        if sequence_first && seq > 1 && heads > 1 {
            let input = builder.float_input([batch, seq, heads, channels])?;
            transpose_sequence(builder, input, batch, seq, heads, channels)
        } else {
            builder.float_input([1, batch * heads, seq, channels])
        }
    };
    let (q, mut k, mut v) = if let Some(pages) = pages {
        (
            bind(&mut builder, qh, queries, depth)?,
            builder.float_input(indexed_shape(pages, kh, depth))?,
            builder.float_input(indexed_shape(pages, kh, value_depth))?,
        )
    } else if packed {
        let input =
            builder.float_input([batch, queries, 1, qh * depth + kh * (depth + value_depth)])?;
        let mut select = |offset, heads, channels| {
            let value = builder.slice_value(
                input,
                [batch, queries, 1, heads * channels],
                [0, 0, 0, offset, 1, 1, 1, 1],
            )?;
            transpose_sequence(&mut builder, value, batch, queries, heads, channels)
        };
        (
            select(0, qh, depth)?,
            select(qh * depth, kh, depth)?,
            select((qh + kh) * depth, kh, value_depth)?,
        )
    } else {
        (
            bind(&mut builder, qh, queries, depth)?,
            bind(&mut builder, kh, keys, depth)?,
            bind(&mut builder, kh, keys, value_depth)?,
        )
    };
    let mask = if let Some([batches, heads, q, k]) = mask_shape {
        let shape = [1, batches * heads, q, k];
        use super::indexed::MaskStorage;
        let (tensor, boolean) = match pages.map(|p| p.mask_storage) {
            Some(MaskStorage::Packed) => {
                // Positive validated channel extent. Round each row independently.
                (
                    builder.word_input([1, batches * heads, q, 1 + (k - 1) / 32])?,
                    true,
                )
            }
            Some(MaskStorage::Bias) | None => (builder.float_input(shape)?, false),
        };
        Some(Bias {
            tensor,
            batches,
            heads,
            scalar: scalar != 0,
            boolean,
        })
    } else {
        None
    };
    let limits = pages
        .and_then(|p| p.bounds)
        .map(|shape| {
            let [b, h, q, words] = shape;
            builder
                .word_input([1, b * h, q, words])
                .map(|port| (port, shape))
        })
        .transpose()?;
    let prior = if past > 0 {
        Some((
            builder.float_input([1, batch * kh, past, depth])?,
            builder.float_input([1, batch * kh, past, value_depth])?,
        ))
    } else {
        None
    };
    let lengths = external
        .then(|| builder.word_input([1, 1, 1, batch]))
        .transpose()?;
    if contrib {
        let lengths = lengths.ok_or_else(|| {
            EpError::KernelFailed("Drift GroupQueryAttention requires cache lengths".into())
        })?;
        k = cache(&mut builder, k, prior.map(|v| v.0), lengths, capacity, kh)?;
        v = cache(&mut builder, v, prior.map(|v| v.1), lengths, capacity, kh)?;
    } else if let Some((past_k, past_v)) = prior {
        k = builder.concat(&[past_k, k], [1, batch * kh, keys + past, depth], 2)?;
        v = builder.concat(&[past_v, v], [1, batch * kh, keys + past, value_depth], 2)?;
    }
    let table = pages
        .map(|p| {
            builder
                .word_input([1, 1, 1, batch * p.columns])
                .map(|t| (p, t))
        })
        .transpose()?;
    if let Some((pages, blocks)) = table
        && builder.supports_subgroup()
        && stream::eligible(d, pages.log_normalizer)
    {
        let outputs = stream::emit(
            &mut builder,
            d,
            pages,
            [q, k, v, blocks],
            lengths,
            mask,
            limits,
        )?;
        return builder.finish(&outputs);
    }
    if pages.is_some_and(|p| p.log_normalizer) {
        return Err(EpError::KernelFailed("indexed Attention log normalizers require the streaming subgroup shader, recompile for the selected device".into()));
    }
    // Recheck at preparation in case a private rewrite is presented to a
    // backend with different capabilities. Never allocate oversized scores.
    if pages.is_some()
        && super::checked_dims(&[batch as usize, qh as usize, queries as usize, keys as usize])
            .is_none()
    {
        return Err(EpError::KernelFailed("indexed Attention scores exceed the Drift tensor limit on this backend, reduce the query batch or use a streaming provider".into()));
    }
    let layout = |width| match table {
        Some((pages, table)) => CacheLayout::Indexed {
            table,
            pages,
            batches: batch,
            kv_heads: kh,
            width,
        },
        None => CacheLayout::Dense,
    };
    let logits = scores_with_cache(
        &mut builder,
        q,
        k,
        ScoreOptions {
            query_heads: qh,
            lengths,
            mask,
            right,
            causal_offset: past,
            scale: f32::from_bits(scale as u32),
            softcap: f32::from_bits(softcap as u32),
            split_scale: !contrib,
            window,
            padding: None,
            finite_causal_fill: false,
            bfloat: false,
            exporter_bias: false,
            empty_external_bias: false,
        },
        layout(depth),
        None,
        limits,
    )?;
    let probability = softmax(&mut builder, logits, None, false)?;
    let mut output = values_with_bound(
        &mut builder,
        probability,
        v,
        false,
        None,
        false,
        layout(value_depth),
    )?;
    if sequence_first && queries > 1 && qh > 1 {
        output = builder.reshape(output, [batch, qh, queries, value_depth])?;
        output = builder.transpose(output, [0, 2, 1, 3], [batch, queries, qh, value_depth])?;
    }
    if present {
        if past == 0 && !contrib {
            k = copy(&mut builder, k)?;
            v = copy(&mut builder, v)?;
        }
        builder.finish(&[output, k, v])
    } else {
        builder.finish(&[output])
    }
}

const COPY: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  args.output.Write(args.src.Read(x, y, s, b), x, y, s, b);
}
"#;

pub(crate) fn compile_multi_head(
    api: &Api,
    d: [i32; 16],
    mask_shape: Option<[i32; 4]>,
    split_scale: bool,
) -> Result<crate::drift::HostExecutable> {
    use crate::lowering_binary::ElementwiseOperation;
    let [
        batch,
        heads,
        queries,
        keys,
        past,
        depth,
        value_depth,
        requested,
        flags,
        scale,
        padding_mode,
        padding_words,
        filter,
        _,
        _,
        _,
    ] = d;
    let mut builder = Builder::new(api)?;
    let pretransposed = flags & 1 != 0;
    let total = keys + past;
    let q = builder.float_input([batch, queries, 1, heads * depth])?;
    let mut k = builder.float_input(if pretransposed {
        [1, batch * heads, keys, depth]
    } else {
        [batch, keys, 1, heads * depth]
    })?;
    let mut v = builder.float_input(if pretransposed {
        [1, batch * heads, keys, value_depth]
    } else {
        [batch, keys, 1, heads * value_depth]
    })?;
    let bias = if flags & 2 != 0 {
        let width = i64::from(heads) * (2 * i64::from(depth) + i64::from(value_depth));
        if width > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift MultiHeadAttention projection bias exceeds GPU capacity".into(),
            ));
        }
        Some(builder.float_input([1, 1, 1, width as i32])?)
    } else {
        None
    };
    let normalize = |builder: &mut Builder<'_>, mut input: Value, seq, channels, offset| {
        if let Some(bias) = bias {
            let slice = builder.slice_value(
                bias,
                [1, 1, 1, heads * channels],
                [0, 0, 0, offset, 1, 1, 1, 1],
            )?;
            let slice = builder.tile(slice, input.shape())?;
            input = builder.elementwise(ElementwiseOperation::Add, input, slice, input.shape())?;
        }
        transpose_sequence(builder, input, batch, seq, heads, channels)
    };
    let q = normalize(&mut builder, q, queries, depth, 0)?;
    if !pretransposed {
        k = normalize(&mut builder, k, keys, depth, heads * depth)?;
        v = normalize(&mut builder, v, keys, value_depth, 2 * heads * depth)?;
    }
    let padding = if padding_mode != 0 {
        let words = match padding_mode {
            1 => i64::from(batch),
            2 => 3 * i64::from(batch) + 2,
            3 => i64::from(batch) * i64::from(total),
            _ => i64::from(batch) * i64::from(queries) * i64::from(total),
        } * i64::from(padding_words);
        if words > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift MultiHeadAttention padding mask exceeds GPU capacity".into(),
            ));
        }
        let tensor = builder.word_input([1, 1, 1, words as i32])?;
        Some(Padding {
            tensor,
            mode: padding_mode,
            words: padding_words,
            filter: f32::from_bits(filter as u32),
        })
    } else {
        None
    };
    let mask = if let Some([batches, heads, queries, keys]) = mask_shape {
        let tensor = builder.float_input([1, batches * heads, queries, keys])?;
        Some(Bias {
            tensor,
            batches,
            heads,
            scalar: false,
            boolean: false,
        })
    } else {
        None
    };
    if past > 0 {
        let past_k = builder.float_input([1, batch * heads, past, depth])?;
        let past_v = builder.float_input([1, batch * heads, past, value_depth])?;
        k = builder.concat(&[past_k, k], [1, batch * heads, total, depth], 2)?;
        v = builder.concat(&[past_v, v], [1, batch * heads, total, value_depth], 2)?;
    }
    let logits = scores(
        &mut builder,
        q,
        k,
        ScoreOptions {
            query_heads: heads,
            lengths: None,
            mask,
            right: (flags & 4 != 0 && queries > 1).then_some(0),
            causal_offset: past,
            scale: f32::from_bits(scale as u32),
            softcap: 0.0,
            split_scale,
            window: -1,
            padding,
            finite_causal_fill: true,
            bfloat: false,
            exporter_bias: false,
            empty_external_bias: false,
        },
    )?;
    let probability = softmax(&mut builder, logits, None, false)?;
    let joined = values(&mut builder, probability, v, false, None)?;
    let joined = builder.reshape(joined, [batch, heads, queries, value_depth])?;
    let output = builder.transpose(joined, [0, 2, 1, 3], [batch, queries, heads, value_depth])?;
    let mut outputs = vec![output];
    for (flag, tensor) in [(2, k), (4, v)] {
        if requested & flag != 0 {
            outputs.push(if past == 0 && pretransposed {
                copy(&mut builder, tensor)?
            } else {
                tensor
            });
        }
    }
    if requested & 8 != 0 {
        outputs.push(logits);
    }
    builder.finish(&outputs)
}

pub(crate) fn compile_packed(
    api: &Api,
    [
        tokens,
        heads,
        depth,
        value_depth,
        batch,
        padded,
        flags,
        scale,
        storage,
    ]: [i32; 9],
    segments: &[i32],
    mask_shape: Option<[i32; 4]>,
) -> Result<crate::drift::HostExecutable> {
    use crate::lowering_binary::ElementwiseOperation;
    use crate::region::builder::WordFormat;
    let mut builder = Builder::new(api)?;
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let bind = |builder: &mut Builder<'_>, shape: [i32; 4]| {
        if format.is_some() {
            let value = builder.flat_float_input(shape.iter().product(), format)?;
            builder.reshape(value, shape)
        } else {
            builder.float_input(shape)
        }
    };
    let q_width = heads * depth;
    let v_width = heads * value_depth;
    let (mut q, mut k, mut v) = if flags & 1 != 0 {
        let packed = bind(&mut builder, [tokens, heads, 3, depth])?;
        let mut plane = |index| {
            let part = builder.slice_value(
                packed,
                [tokens, heads, 1, depth],
                [0, 0, index, 0, 1, 1, 1, 1],
            )?;
            builder.reshape(part, [1, 1, tokens, q_width])
        };
        (plane(0)?, plane(1)?, plane(2)?)
    } else {
        (
            bind(&mut builder, [1, 1, tokens, q_width])?,
            bind(&mut builder, [1, 1, tokens, q_width])?,
            bind(&mut builder, [1, 1, tokens, v_width])?,
        )
    };
    if flags & 2 != 0 {
        let width = i64::from(q_width) * 2 + i64::from(v_width);
        if width > i64::from(i32::MAX - 3) {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMultiHeadAttention bias exceeds GPU capacity".into(),
            ));
        }
        let bias = bind(&mut builder, [1, 1, 1, width as i32])?;
        let add = |builder: &mut Builder<'_>, input: Value, offset, width| {
            let bias =
                builder.slice_value(bias, [1, 1, 1, width], [0, 0, 0, offset, 1, 1, 1, 1])?;
            let bias = builder.tile(bias, input.shape())?;
            builder.elementwise(ElementwiseOperation::Add, input, bias, input.shape())
        };
        q = add(&mut builder, q, 0, q_width)?;
        k = add(&mut builder, k, q_width, q_width)?;
        v = add(&mut builder, v, 2 * q_width, v_width)?;
    }
    let mask = if let Some([batches, mask_heads, _, _]) = mask_shape {
        Some((
            bind(&mut builder, [1, batches * mask_heads, padded, padded])?,
            batches,
            mask_heads,
        ))
    } else {
        None
    };
    let mut parts = Vec::with_capacity(batch as usize);
    let mut start = 0;
    for (sequence, &len) in segments.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let split = |builder: &mut Builder<'_>, input, channels| {
            let rows = if len == tokens {
                input
            } else {
                builder.slice_value(
                    input,
                    [1, 1, len, heads * channels],
                    [0, 0, start, 0, 1, 1, 1, 1],
                )?
            };
            transpose_sequence(builder, rows, 1, len, heads, channels)
        };
        let qr = split(&mut builder, q, depth)?;
        let kr = split(&mut builder, k, depth)?;
        let vr = split(&mut builder, v, value_depth)?;
        let bias = if let Some((mask, batches, mask_heads)) = mask {
            let offset = if batches == 1 {
                0
            } else {
                sequence as i32 * mask_heads
            };
            let tensor = builder.slice_value(
                mask,
                [1, mask_heads, len, len],
                [0, offset, 0, 0, 1, 1, 1, 1],
            )?;
            Some(Bias {
                tensor,
                batches: 1,
                heads: mask_heads,
                scalar: false,
                boolean: false,
            })
        } else {
            None
        };
        let logits = scores(
            &mut builder,
            qr,
            kr,
            ScoreOptions {
                query_heads: heads,
                lengths: None,
                mask: bias,
                right: None,
                causal_offset: 0,
                scale: f32::from_bits(scale as u32),
                softcap: 0.0,
                split_scale: false,
                window: -1,
                padding: None,
                finite_causal_fill: false,
                bfloat: storage == 2,
                exporter_bias: false,
                empty_external_bias: false,
            },
        )?;
        let probability = softmax(&mut builder, logits, None, false)?;
        let context = values(&mut builder, probability, vr, storage == 2, None)?;
        let rows = builder.transpose(context, [0, 2, 1, 3], [1, len, heads, value_depth])?;
        parts.push(builder.reshape(rows, [1, 1, len, v_width])?);
        start += len;
    }
    let output = match parts.as_slice() {
        [single] => *single,
        _ => builder.concat(&parts, [1, 1, tokens, v_width], 2)?,
    };
    if format.is_some() {
        let count = tokens * v_width;
        let flat = builder.reshape(output, [1, 1, 1, count])?;
        builder.finish_flat_float(flat, count, format)
    } else {
        builder.finish(&[output])
    }
}

// Preserve IEEE addition when the GPU compiler treats arithmetic with a
// statically known infinity as undefined under fast math.
const ADD_NEGATIVE_INFINITY: &str = r#"
          {
            uint score_bits = ucl::Reinterpret<float, uint>(score);
            uint magnitude = score_bits & 0x7fffffffu;
            if (score_bits == 0x7f800000u || magnitude > 0x7f800000u) {
              score = ucl::Reinterpret<uint, float>(0x7fc00000u);
            } else {
              score = negative_infinity;
            }
          }
"#;
