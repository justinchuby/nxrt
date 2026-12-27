//! One 32-lane subgroup owns a query row. Revisit K to normalize before
//! touching V. Neither scores nor probabilities leave the subgroup.
use super::super::indexed::Pages;
use super::{Bias, Builder, Result, Value, indexed_read, literal};

pub(crate) fn eligible(d: [i32; 16]) -> bool {
    let [_, _, _, queries, keys, _, depth, width, ..] = d;
    // Keep short rows on the parallel score path. One lane can write
    // one float4. The second dot pass is limited to 32 input slices.
    queries > 1 && (512..=i32::MAX - 32).contains(&keys) && depth <= 128 && width <= 128
}

pub(super) fn emit(
    builder: &mut Builder<'_>,
    d: [i32; 16],
    pages: Pages,
    [query, key, value, lengths, blocks]: [Value; 5],
    mask: Option<Bias>,
) -> Result<Value> {
    let [
        batch,
        heads,
        kh,
        queries,
        _,
        _,
        _,
        width,
        flags,
        scale,
        cap,
        _,
        _,
        window,
        ..,
    ] = d;
    let mut ports = vec![
        (c"query", query),
        (c"key", key),
        (c"value", value),
        (c"lengths", lengths),
        (c"blocks", blocks),
    ];
    let group = heads / kh;
    let start = if window > 0 {
        format!("max(0, max(0, frontier) - {})", window - 1)
    } else {
        "0".into()
    };
    let end = if flags & 1 != 0 {
        "frontier + 1"
    } else {
        "valid"
    };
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
            &indexed_read(pages, kh, "key", "kpos", "key_head", "d"),
        );
    let read_value = indexed_read(pages, kh, "value", "token", "key_head", "lane");
    let neg = literal(f32::NEG_INFINITY);
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int qpos = ucl::GetGlobalId<1>();
  int head = ucl::GetGlobalId<2>();
  int batch = head / {heads};
  int key_head = head / {group};
  int valid = args.lengths.Read(0, 0, batch / 4, 0)[batch % 4];
  int frontier = valid - {queries} + qpos;
  int start = {start};
  int end = {end};
  float maximum = {neg};
  float total = 0.0f;
  float4 result = ucl::Init<float4>(0.0f);
  for (int pass = 0; pass < 2; ++pass) {{
    for (int base = start; base < end; base += 32) {{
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
          result = ucl::Init<float4>(ucl::Reinterpret<uint, float>(0x7fc00000u));
          total = 0.0f;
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
    if (total == 0.0f) break;
  }}
  if (lane < args.output.Slices()) args.output.Write(result, qpos, head, lane, 0);
}}
"#
    );
    builder.named_shader_workgroup(
        ports,
        [1, batch * heads, queries, width],
        [32, queries, batch * heads],
        [32, 1, 1],
        &source,
    )
}
