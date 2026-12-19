use nxrt_ep_api::Result;
use nxrt_ep_ops::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};

use super::{Builder, Value, error};

const PRIVATE_BYTES: usize = 2048;

pub(super) fn validate_workspace(classes: usize) -> Result<()> {
    if classes < 2
        || classes
            .checked_add(2)
            .and_then(|width| classes.checked_mul(width))
            .and_then(|floats| floats.checked_mul(size_of::<f32>()))
            .is_none_or(|bytes| bytes > PRIVATE_BYTES)
    {
        return Err(error(format_args!(
            "{classes}-class SVM calibration exceeds Drift's {PRIVATE_BYTES}-byte per-row private array budget; use fewer classes or a provider with a larger calibration workspace"
        )));
    }
    Ok(())
}

pub(super) fn emit(
    builder: &mut Builder<'_>,
    margins: Value,
    classes: usize,
    slopes: &[f32],
    offsets: &[f32],
) -> Result<Value> {
    validate_workspace(classes)?;
    let pairs = classes * (classes - 1) / 2;
    let [_, _, rows, columns] = margins.shape();
    if slopes.len() != pairs || offsets.len() != pairs || columns != pairs as i32 {
        return Err(error(
            "SVM calibration requires one margin, slope, and offset per class pair",
        ));
    }
    let slopes = builder.float_constant([1, 1, 1, pairs as i32], slopes)?;
    let offsets = builder.float_constant([1, 1, 1, pairs as i32], offsets)?;
    let shader = SHADER
        .replace("{classes}", &classes.to_string())
        .replace("{cells}", &(classes * classes).to_string())
        .replace("{floor}", &format!("{SVM_MIN_PAIR_PROBABILITY:e}f"))
        .replace(
            "{tolerance}",
            &format!("{:e}f", SVM_COUPLING_TOLERANCE / classes as f32),
        )
        .replace(
            "{iterations}",
            &SVM_COUPLING_MIN_ITERATIONS.max(classes).to_string(),
        );
    builder.named_shader(
        [
            (c"margins", margins),
            (c"slopes", slopes),
            (c"offsets", offsets),
        ],
        [1, 1, rows, classes as i32],
        &shader,
    )
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  // Solve the whole simplex once per sample, then write all of its channel slices.
  if (row >= args.output.Width() || ucl::GetGlobalId<2>() != 0) return;
  const int classes = {classes};
  float q[{cells}];
  float p[{classes}];
  float qp[{classes}];
  for (int i = 0; i < classes; ++i) q[i * classes + i] = 0.0f;
  int pair = 0;
  bool invalid = false;
  for (int i = 0; i < classes; ++i) {
    for (int j = i + 1; j < classes; ++j) {
      int slice = pair / 4;
      int lane = pair % 4;
      float4 s = args.margins.Read(row, 0, slice, 0);
      float4 a = args.slopes.Read(0, 0, slice, 0);
      float4 b = args.offsets.Read(0, 0, slice, 0);
      float logit = a[lane] * s[lane] + b[lane];
      invalid = invalid || (ucl::Reinterpret<float, uint>(logit) & 0x7fffffffu) > 0x7f800000u;
      float exponential = exp(-fabs(logit));
      float r = clamp((logit >= 0.0f ? exponential : 1.0f) / (1.0f + exponential),
                      {floor}, 1.0f - {floor});
      float reverse = 1.0f - r;
      q[i * classes + i] += reverse * reverse;
      q[j * classes + j] += r * r;
      q[i * classes + j] = -r * reverse;
      q[j * classes + i] = -r * reverse;
      ++pair;
    }
  }
  for (int i = 0; i < classes; ++i) p[i] = 1.0f / ucl::Convert<float>(classes);
  if (!invalid) {
    for (int iteration = 0; iteration < {iterations}; ++iteration) {
      float pqp = 0.0f;
      for (int i = 0; i < classes; ++i) {
        qp[i] = 0.0f;
        for (int j = 0; j < classes; ++j) qp[i] += q[i * classes + j] * p[j];
        pqp += p[i] * qp[i];
      }
      float residual = 0.0f;
      for (int i = 0; i < classes; ++i) residual = max(residual, fabs(qp[i] - pqp));
      if (residual < {tolerance}) break;
      for (int i = 0; i < classes; ++i) {
        float diagonal = q[i * classes + i];
        float diff = (pqp - qp[i]) / diagonal;
        float scale = 1.0f + diff;
        p[i] += diff;
        pqp = (pqp + diff * (diff * diagonal + 2.0f * qp[i])) / (scale * scale);
        for (int j = 0; j < classes; ++j) {
          qp[j] = (qp[j] + diff * q[i * classes + j]) / scale;
          p[j] /= scale;
        }
      }
    }
  }
  for (int slice = 0; slice < args.output.Slices(); ++slice) {
    float4 result = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      int i = slice * 4 + lane;
      if (i < classes) {
        result[lane] = invalid ? ucl::Reinterpret<uint, float>(0x7fc00000u) : p[i];
      }
    }
    args.output.Write(result, row, 0, slice, 0);
  }
}
"#;
