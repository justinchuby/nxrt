//! FP32 grouped spatial normalization with a fused spatial affine epilogue.
use super::*;

// A complete float4 must never straddle channels. Leave small groups
// on the ordinary path to avoid compiling a separate spatial shader.
pub(super) fn aligned([_, _, _, width]: [i32; 4], [_, _, _, size]: [i32; 4]) -> bool {
    width % 4 == 0 && size >= 1024
}

pub(super) fn emit(
    builder: &mut Builder,
    shape: [i32; 4],
    centered: &Value,
    inverse: &Value,
    scale: &Value,
    bias: &Value,
) -> Result<Value> {
    let [batch, channels, height, width] = shape;
    let slices = width / 4;
    let groups = centered.shape()[2] / batch;
    // Keep each FP32 rounding point through the channel affine. Even
    // a single contraction here can change later low-precision inputs.
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  if (s >= {slices} || y >= {height} || plane >= {planes}) return;
  int b = plane / {channels};
  int c = plane % {channels};
  int row = plane / {per_group};
  int idx = ((plane % {per_group}) * {height} + y) * {slices} + s;
  float v = args.inverse.Read(row, 0, 0, 0).x;
  float gain = args.gain.Read(0,0,c/4,0)[c%4];
  float bias = args.bias.Read(0,0,c/4,0)[c%4];
  float4 result;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 z = args.src.Read(row,0,idx,0) * v;
    result = z * gain + bias;
  }}
  args.output.Write(result, y, c, s, b);
}}
"#,
        planes = batch * channels,
        per_group = channels / groups
    );
    // SAFETY: one vector per input coordinate. The checked ONNX group
    // geometry partitions each batch evenly and both affine ports span C.
    Ok(unsafe {
        builder.shader(
            &shader,
            &[
                (c"src", centered),
                (c"inverse", inverse),
                (c"gain", scale),
                (c"bias", bias),
            ],
            &[(c"output", Tensor::new(shape, Scalar::F32)?)],
            Some([slices as u32, height as u32, (batch * channels) as u32]),
            None,
        )?
    }[0]
    .clone())
}

#[test]
fn spatial_affine_requires_complete_channel_vectors() {
    assert!(aligned([2, 6, 43, 12], [1, 1, 6, 1032]));
    assert!(!aligned([2, 6, 64, 9], [1, 1, 6, 1152]));
    assert!(!aligned([2, 6, 8, 8], [1, 1, 6, 128]));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_spatial_group_matches_unfused_rounding() -> anyhow::Result<()> {
    // The same logical rows in rank three take the unfused path.
    let gain = [1.3003, -0.701, 2.5011, 0.103];
    let bias = [-0.20013, 0.5007, 1.5001, 0.803];
    for (h, w) in [(16, 32), (43, 12), (32, 64)] {
        let data: Vec<_> = (0..8 * h * w)
            .map(|i| {
                let offset = [8192., -8192., 1.25, -0.75][i / (2 * h * w)];
                offset + ((i * 37 % 251) as f32 - 125.) * 0.0071
            })
            .collect();
        let run = |shape: &[usize]| {
            run_static_metal(
                &group_graph(DataType::Float32, shape, 1e-5),
                &[&data, &gain, &bias],
            )
        };
        let reference = run(&[2, 4, h * w])?;
        let y = run(&[2, 4, h, w])?;
        for (i, (actual, expected)) in y.iter().zip(reference).enumerate() {
            assert!(actual.is_finite());
            assert_eq!(actual.to_bits(), expected.to_bits(), "{h}x{w} at {i}");
        }
    }
    Ok(())
}
