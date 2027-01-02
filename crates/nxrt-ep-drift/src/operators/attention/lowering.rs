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

// The dense path has four valid keys per probability vector. Issue the
// independent loads together, then accumulate in key order. Zero weights
// must still suppress NaNs in masked value rows.
const VALUES_ALIGNED: &str = r#"
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 prob = args.probabilities.Read(qpos, head, block, 0);
    float4 v0 = args.values.Read(block * 4, value_head, slice, 0);
    float4 v1 = args.values.Read(block * 4 + 1, value_head, slice, 0);
    float4 v2 = args.values.Read(block * 4 + 2, value_head, slice, 0);
    float4 v3 = args.values.Read(block * 4 + 3, value_head, slice, 0);
    if (prob.x != 0.0f) sum += prob.x * v0;
    if (prob.y != 0.0f) sum += prob.y * v1;
    if (prob.z != 0.0f) sum += prob.z * v2;
    if (prob.w != 0.0f) sum += prob.w * v3;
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

mod scores;
pub(crate) use scores::*;

mod softmax;
pub(crate) use softmax::*;

mod decode;
pub(crate) use decode::*;

mod prefill;
pub(crate) use prefill::*;

mod sparse;
pub(crate) use sparse::*;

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

// A short query axis alone cannot fill more than one SIMD group per
// head. Amortize the parallel scan over at least two 32-lane float4 tiles.
pub(super) fn short_query_rows(queries: i32, keys: i32) -> bool {
    (2..=32).contains(&queries) && keys >= 256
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
    let [b, heads, q, channels] = B::shape(&probabilities);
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
    } else if !bound
        && read_value.is_none()
        && channels == keys
        && keys % 4 == 0
        && short_query_rows(q, keys)
    {
        parts.push(VALUES_ALIGNED);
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

mod compilation;
pub(crate) use compilation::*;
