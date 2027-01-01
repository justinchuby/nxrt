//! One invocation per short row. Reductions over all four physical lanes
//! can include padding or multiply a masked infinity by a zero lane mask.
//! Read and sum only logical channels, in token order.
pub(crate) fn grid([batch, height, width, channels]: [i32; 4]) -> Option<[i32; 3]> {
    (1..=64)
        .contains(&channels)
        .then_some([width.checked_mul(batch)?, height, 1])
}

pub(crate) const ROW: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.output.Width() || y >= args.output.Height() || ucl::GetGlobalId<2>() != 0) return;
  int channels = args.output.Channels();
  int slices = args.output.Slices();
  float peak = -INFINITY;
  for (int s = 0; s < slices; ++s) {
    float4 v = args.input.Read(x,y,s,b);
    for (int i = 0; i < 4 && 4*s+i < channels; ++i) peak = max(peak,v[i]);
  }
  float sum = 0.0f;
  for (int s = 0; s < slices; ++s) {
    float4 v = exp(args.input.Read(x,y,s,b) - peak);
    for (int i = 0; i < 4 && 4*s+i < channels; ++i) sum += v[i];
  }
  for (int s = 0; s < slices; ++s) {
    float4 p = exp(args.input.Read(x,y,s,b) - peak) / sum;
    for (int i = 0; i < 4; ++i) if (4*s+i >= channels) p[i] = 0.0f;
    args.output.Write(p,x,y,s,b);
  }
}
"#;
