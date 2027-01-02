//! Preserve the FP32 division boundary when following arithmetic is linked.
use super::{
    Result,
    builder::{Builder, Scalar, Tensor, Value},
};

pub(super) fn emit(builder: &mut Builder, left: &Value, right: &Value) -> Result<Value> {
    let output = Tensor::new(left.shape(), Scalar::F32)?;
    // SAFETY: the caller validates matching storage and right-to-left BHWC broadcast.
    let mut outputs = unsafe {
        builder.shader(
            SOURCE,
            &[(c"lhs", left), (c"rhs", right)],
            &[(c"output", output)],
            None,
            None,
        )
    }?;
    Ok(outputs.remove(0))
}

pub(crate) const SOURCE: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 numerator = args.lhs.Read(x, y, s, b);
  float4 denominator = args.rhs.Read(args.rhs.Width() == 1 ? 0 : x,
      args.rhs.Height() == 1 ? 0 : y, args.rhs.Slices() == 1 ? 0 : s,
      args.rhs.Batch() == 1 ? 0 : b);
  if (args.rhs.Channels() == 1) denominator = float4(denominator.x);
  volatile float4 quotient = numerator / denominator;
  args.output.Write(quotient, x, y, s, b);
}
"#;
