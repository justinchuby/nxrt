//! One workgroup owns a query row. Revisit K to normalize before touching
//! V. Neither scores nor probabilities leave the workgroup.
use super::super::indexed::Pages;
use super::{Bias, Builder, Result, Value, indexed_read, literal};

const LONG_ROW: i32 = 512;

pub(crate) fn eligible(d: [i32; 16], log_normalizer: bool) -> bool {
    let [_, _, _, queries, keys, _, depth, width, ..] = d;
    // Keep short rows on the parallel score path unless the denominator
    // is requested. Only this shader returns it directly. Each lane
    // writes one float4. The second dot pass is limited to 32 input slices.
    queries >= 1
        && (1..=i32::MAX - 32).contains(&keys)
        && (keys >= LONG_ROW || log_normalizer)
        && depth <= 128
        && width <= 128
}

// A single query offers little parallel work across rows. Stripe its
// 32-key tiles across subgroups when both thread and scratch limits allow.
// The last tile increment must fit signed shader arithmetic.
fn subgroups(queries: i32, keys: i32, slices: i32, max_x: u32, bytes: u32) -> i32 {
    if queries != 1 || keys < LONG_ROW {
        return 1;
    }
    for n in [8, 4, 2] {
        let storage = 2 * 4 * n + 16 * slices * (n - 1);
        if keys <= i32::MAX - 32 * n && (32 * n) as u32 <= max_x && storage as u32 <= bytes {
            return n;
        }
    }
    1
}

// All subgroups must reach both barriers, even for an empty stripe or a
// NaN score. A negative denominator signals a NaN. Rescale the local sums
// to the global maximum before any zero-weight value can be read.
fn merge(groups: i32, slices: i32, neg: &str) -> (String, String, String) {
    if groups == 1 {
        return Default::default();
    }
    let scratch = format!(
        r#"
  threadgroup float maxima[{groups}];
  threadgroup float totals[{groups}];
  threadgroup float4 partial[{partials}];"#,
        partials = (groups - 1) * slices
    );
    let normalize = format!(
        r#"
    if (pass == 0) {{
      if (lane == 0) {{
        maxima[stripe] = maximum;
        totals[stripe] = total;
      }}
      ucl::SyncThreads<WorkGroup, Local>();
      float m = lane < {groups} ? maxima[lane] : {neg};
      float t = lane < {groups} ? totals[lane] : 0.0f;
      maximum = simd_max(m);
      bool inf = ucl::Reinterpret<float, uint>(maximum) == 0x7f800000u;
      float w = t <= 0.0f ? 0.0f : (m == maximum ? t : (inf ? 0.0f : t * exp(m - maximum)));
      total = ucl::SubGroupReduceAdd(w);
      if (simd_max(t < 0.0f ? 1 : 0) != 0) total = -1.0f;
    }}"#
    );
    let reduce = format!(
        r#"
  if (stripe > 0 && lane < {slices}) partial[(stripe - 1) * {slices} + lane] = result;
  ucl::SyncThreads<WorkGroup, Local>();
  if (stripe > 0) return;
  if (lane < {slices}) {{
    for (int s = 0; s < {others}; ++s) result += partial[s * {slices} + lane];
  }}"#,
        others = groups - 1
    );
    (scratch, normalize, reduce)
}

pub(super) fn emit(
    builder: &mut Builder<'_>,
    d: [i32; 16],
    pages: Pages,
    [query, key, value, blocks]: [Value; 4],
    lengths: Option<Value>,
    mask: Option<Bias>,
    limits: Option<(Value, [i32; 4])>,
) -> Result<Vec<Value>> {
    let [
        batch,
        heads,
        kh,
        queries,
        keys,
        _,
        depth,
        width,
        flags,
        scale,
        cap,
        _,
        _,
        window,
        lookahead,
        _,
    ] = d;
    let mut ports = vec![
        (c"query", query),
        (c"key", key),
        (c"value", value),
        (c"blocks", blocks),
    ];
    // A fixed ONNX bank aligns query zero with key zero. Explicit lengths
    // align the last query with the final live key in each batch instead.
    let bounds = if let Some(lengths) = lengths {
        ports.push((c"lengths", lengths));
        format!(
            "int valid = args.lengths.Read(0, 0, batch / 4, 0)[batch % 4];\n  int frontier = valid - {queries} + qpos;"
        )
    } else {
        format!("int valid = {keys};\n  int frontier = qpos;")
    };
    let group = heads / kh;
    let mut start = if window > 0 {
        format!("max(0, max(0, frontier) - {})", window - 1)
    } else {
        "0".into()
    };
    // Subtract the invisible suffix instead of adding a potentially
    // large distance to the frontier. The left edge stays unshifted.
    let mut end = if flags & 1 != 0 {
        let span = if lengths.is_some() { queries } else { keys };
        format!("valid - max(0, {} - qpos)", span - 1 - lookahead)
    } else {
        "valid".to_owned()
    };
    if let Some((port, shape)) = limits {
        ports.push((c"limits", port));
        let read = super::read_bounds(shape, heads);
        if shape[3] == 2 {
            // Clamp before stripe arithmetic, including for an empty
            // interval whose start is INT32_MAX.
            start = format!("max({start}, min(valid, {read}.x))");
            end = format!("min({end}, {read}.y)");
        } else {
            end = format!("min({end}, {read}.x)");
        }
    }
    let mut visibility = String::new();
    let mut bias = String::new();
    if let Some(mask) = mask {
        ports.push((c"mask", mask.tensor));
        let mb = if mask.batches == 1 { "0" } else { "batch" };
        let mh = if mask.heads == 1 {
            "0".to_owned()
        } else {
            format!("head % {heads}")
        };
        let mq = if mask.tensor.shape()[2] == 1 {
            "0"
        } else {
            "qpos"
        };
        let mk = if mask.scalar { "0" } else { "kpos" };
        let row = format!("{mb} * {} + {mh}", mask.heads);
        if mask.boolean {
            visibility = format!(
                r#"
      int word = {mk} / 32;
      if (keep && word < args.mask.Channels()) {{
        int4 words = args.mask.Read({mq}, {row}, word / 4, 0);
        uint bits = ucl::Reinterpret<int, uint>(words[word % 4]);
        keep = (bits & (1u << ucl::Convert<uint>({mk} % 32))) != 0u;
      }} else {{
        keep = false;
      }}"#
            );
        } else {
            visibility = format!("keep = keep && {mk} < args.mask.Channels();");
            bias = format!("score += args.mask.Read({mq}, {row}, {mk} / 4, 0)[{mk} % 4];");
        }
    }
    let cap = f32::from_bits(cap as u32);
    let cap_score = if cap > 0. {
        let cap = literal(cap);
        format!("score = {cap} * tanh(score / {cap});")
    } else {
        String::new()
    };
    let dot = super::SCORE_FP32
        .replace(
            "args.root_scale",
            &literal(f32::from_bits(scale as u32).sqrt()),
        )
        .replace(
            "args.key.Read(kpos, key_head, d, 0)",
            &indexed_read(pages, kh, depth, ["key", "kpos", "key_head", "d"]),
        );
    let read_value = indexed_read(pages, kh, width, ["value", "token", "key_head", "lane"]);
    let neg = literal(f32::NEG_INFINITY);
    let slices = (width + 3) / 4;
    let groups = subgroups(
        queries,
        keys,
        slices,
        builder.max_workgroup_x(),
        builder.max_workgroup_bytes(),
    );
    let threads = groups * 32;
    let (scratch, normalize, reduce) = merge(groups, slices, &neg);
    // The stripe merge produced a global maximum and shifted sum.
    // After the final barrier only stripe zero can reach these writes.
    let write_log = if pages.log_normalizer {
        r#"
  if (lane == 0) {
    float z = total < 0.0f ? ucl::Reinterpret<uint, float>(0x7fc00000u)
                          : (total == 0.0f ? maximum : maximum + log(total));
    args.normalizer.Write(ucl::Init<float4>(z), qpos, head, 0, 0);
  }"#
    } else {
        ""
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>() % 32;
  int stripe = ucl::GetLocalId<0>() / 32;{scratch}
  int qpos = ucl::GetGlobalId<1>();
  int head = ucl::GetGlobalId<2>();
  int batch = head / {heads};
  int key_head = head / {group};
  {bounds}
  int start = {start};
  int end = {end};
  float maximum = {neg};
  float total = 0.0f;
  float4 result = ucl::Init<float4>(0.0f);
  for (int pass = 0; pass < 2; ++pass) {{
    for (int base = start + stripe * 32; base < end; base += {threads}) {{
      int kpos = base + lane;
      bool keep = kpos < end;
      {visibility}
      if (simd_max(keep ? 1 : 0) == 0) continue;
      float score = {neg};
      if (keep) {{
        score = 0.0f;
        for (int d = 0; d < args.query.Slices(); ++d) {{
{dot}
        }}
        {cap_score}
        {bias}
      }}
      if (pass == 0) {{
        uint raw = ucl::Reinterpret<float, uint>(score);
        if (simd_max((raw & 0x7fffffffu) > 0x7f800000u ? 1 : 0) != 0) {{
          total = -1.0f;
          break;
        }}
        float next = max(maximum, simd_max(score));
        if (ucl::Reinterpret<float, uint>(next) == 0xff800000u) continue;
        bool inf = ucl::Reinterpret<float, uint>(next) == 0x7f800000u;
        float old = next == maximum ? 1.0f : (inf ? 0.0f : exp(maximum - next));
        float w = inf ? (score == next ? 1.0f : 0.0f) : exp(score - next);
        total = total * old + ucl::SubGroupReduceAdd(w);
        maximum = next;
      }} else {{
        bool inf = ucl::Reinterpret<float, uint>(maximum) == 0x7f800000u;
        float p = (inf ? (score == maximum ? 1.0f : 0.0f) : exp(score - maximum)) / total;
        for (int i = 0; i < min(32, end - base); ++i) {{
          float weight = simd_shuffle(p, ushort(i));
          if (lane < args.output.Slices() && weight != 0.0f) {{
            int token = base + i;
            result += weight * {read_value};
          }}
        }}
      }}
    }}
    {normalize}
    if (total <= 0.0f) break;
  }}
  {reduce}{write_log}
  if (total < 0.0f) result = ucl::Init<float4>(ucl::Reinterpret<uint, float>(0x7fc00000u));
  if (lane < args.output.Slices()) args.output.Write(result, qpos, head, lane, 0);
}}
"#
    );
    let mut outputs = vec![(c"output", [1, batch * heads, queries, width])];
    if pages.log_normalizer {
        outputs.push((c"normalizer", [1, batch * heads, queries, 1]));
    }
    builder.multi_output_shader_workgroup(
        &ports,
        &outputs,
        [threads, queries, batch * heads],
        [threads as u32, 1, 1],
        &source,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripes_fit_the_device_and_signed_tile_increment() {
        let select = |threads, bytes| subgroups(1, 32768, 32, threads, bytes);
        assert_eq!(select(256, 3648), 8);
        assert_eq!(select(256, 3647), 4);
        assert_eq!(select(255, 3648), 4);
        assert_eq!(select(64, 528), 2);
        assert_eq!(select(64, 527), 1);
        assert_eq!(select(32, 4096), 1);
        assert_eq!(subgroups(2, 32768, 32, 256, 4096), 1);
        assert_eq!(subgroups(1, 16, 32, 256, 4096), 1);
        assert_eq!(subgroups(1, i32::MAX - 128, 32, 256, 4096), 4);
        assert_eq!(subgroups(1, i32::MAX - 32, 32, 256, 4096), 1);
    }
}
