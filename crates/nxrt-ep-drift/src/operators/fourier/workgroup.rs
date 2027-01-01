//! Cooperative Metal FFT stages over one bounded shared-memory frame.

/// Every transform must fit in local storage; unknown limits retain the staged FFT.
pub(super) fn threads(length: i32, max_threads: u32, max_bytes: u32) -> Option<u32> {
    let length = u32::try_from(length).ok()?;
    if length < 4 || !length.is_power_of_two() || length.checked_mul(8)? > max_bytes {
        return None;
    }
    let threads = (length / 2).min(256);
    (threads <= max_threads).then_some(threads)
}

pub(super) fn shader(length: i32, threads: u32, inverse: bool) -> String {
    let sign = if inverse { "1.0f" } else { "-1.0f" };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int frame = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<0>();
  threadgroup float2 values[{length}];
  for (int pair = lane; pair < {length}/2; pair += {threads}) {{
    float4 data = args.input.Read(0, 0, frame * ({length}/2) + pair);
    values[2*pair] = data.xy;
    values[2*pair+1] = data.zw;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int half_span = 1; half_span < {length}; half_span *= 2) {{
    for (int butterfly = lane; butterfly < {length}/2; butterfly += {threads}) {{
      int local_index = butterfly % half_span;
      int a = butterfly / half_span * (2*half_span) + local_index;
      int b = a + half_span;
      int k = local_index * ({length}/(2*half_span));
      float4 tw = args.twiddle.Read(0, 0, k/2);
      float c = tw[(k%2)*2];
      float s = tw[(k%2)*2+1] * {sign};
      float2 x = values[a];
      float2 y = values[b];
      float2 product = float2(y.x*c - y.y*s, y.x*s + y.y*c);
      values[a] = x + product;
      values[b] = x - product;
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  for (int pair = lane; pair < {length}/2; pair += {threads}) {{
    float2 a = values[2*pair];
    float2 b = values[2*pair+1];
    args.output.Write(float4(a.x, a.y, b.x, b.y), 0, 0, frame * ({length}/2) + pair);
  }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_checks_exact_memory_and_thread_limits() {
        for n in [-1, 0, 1, 2, 3, 6] {
            assert_eq!(threads(n, 256, 32768), None);
        }
        assert_eq!(threads(4, 2, 32), Some(2));
        assert_eq!(threads(1024, 256, 8192), Some(256));
        assert_eq!(threads(2048, 256, 16384), Some(256));
        assert_eq!(threads(2048, 256, 16383), None);
        assert_eq!(threads(2048, 255, 16384), None);
        assert_eq!(threads(4096, 256, 32768), Some(256));
        assert_eq!(threads(8192, 256, 32768), None);
        assert_eq!(threads(2048, 0, 0), None);
        assert_eq!(threads(1 << 30, u32::MAX, u32::MAX), None);
    }
}
