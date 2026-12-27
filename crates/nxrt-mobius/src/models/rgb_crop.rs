//! Antialiased RGB8 bicubic resize followed by a square center crop.
use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};

const UNIT: i32 = 1 << 22;
fn invalid() -> MobiusError {
    MobiusError::InvalidArgument(
        "expected positive RGB dimensions fitting the bicubic crop and graph limits".into(),
    )
}

fn cubic(x: f64) -> f64 {
    let u = x.abs();
    if u < 1.0 {
        ((1.5 * u - 2.5) * u) * u + 1.0
    } else if u < 2.0 {
        ((-0.5 * u + 2.5) * u - 4.0) * u + 2.0
    } else {
        0.0
    }
}

fn integer(op: &mut OpBuilder<'_>, n: i32) -> Result<Value> {
    op.constant(&TensorData::from_raw(
        DataType::Int32,
        vec![],
        n.to_le_bytes().to_vec(),
    ))
}

// Work only on the center pixels that survive the crop. Coefficients at the
// image boundaries are normalized over the available pixels, not padded.
fn resample(
    op: &mut OpBuilder<'_>,
    x: &Value,
    source: usize,
    resized: usize,
    edge: usize,
) -> Result<Value> {
    if source == edge && resized == edge {
        return Ok(x.clone());
    }
    let scale = source as f64 / resized as f64;
    let filter = scale.max(1.);
    let radius = 2. * filter;
    let taps = source.min(2 * (radius.ceil() as usize) + 1);
    let count = edge.checked_mul(taps).ok_or_else(invalid)?;
    op.check_inline_budget(count.checked_mul(12).ok_or_else(invalid)?)?;
    let mut indices = Vec::with_capacity(count * 8);
    let mut weights = Vec::with_capacity(count * 4);
    for i in 0..edge {
        let center = (((resized - edge) / 2 + i) as f64 + 0.5) * scale;
        let start = (center - radius + 0.5) as usize;
        let end = source.min((center + radius + 0.5) as usize);
        let coeff = |j: usize| cubic((j as f64 + 0.5 - center) / filter);
        let total = (start..end).map(coeff).sum::<f64>();
        let mut magnitude = 0i64;
        for j in start..start + taps {
            let w = if j < end {
                (coeff(j) / total * f64::from(UNIT)).round() as i32
            } else {
                0
            };
            magnitude += i64::from(w).abs();
            indices.extend((j.min(source - 1) as i64).to_le_bytes());
            weights.extend(w.to_le_bytes());
        }
        if magnitude * 255 + i64::from(UNIT / 2) > i64::from(i32::MAX) {
            return Err(invalid());
        }
    }
    let index = op.constant(&TensorData::from_raw(
        DataType::Int64,
        vec![edge, taps],
        indices,
    ))?;
    let weight = op.constant(&TensorData::from_raw(
        DataType::Int32,
        vec![edge, taps],
        weights,
    ))?;
    let samples = op.onnx(
        "Gather",
        &[x.into(), (&index).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let products = op.mul(&samples, &weight)?;
    let sum = op.onnx(
        "ReduceSum",
        &[(&products).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    // RGB8 resampling rounds and saturates after each separable pass.
    let half = integer(op, UNIT / 2)?;
    let unit = integer(op, UNIT)?;
    let adjusted = op.add(&sum, &half)?;
    let pixels = op.div(&adjusted, &unit)?;
    let low = integer(op, 0)?;
    let high = integer(op, 255)?;
    op.onnx(
        "Clip",
        &[(&pixels).into(), (&low).into(), (&high).into()],
        &[],
    )
}

/// Input is normalized NCHW RGB in [0,1]. Resize the shortest side to
/// `edge` and return an NCHW FP32 square in [0,1] with RGB8 quantization.
pub fn bicubic_rgb_crop(op: &mut OpBuilder<'_>, image: &Value, edge: usize) -> Result<Value> {
    let info = op.type_info(image)?.ok_or_else(invalid)?;
    let [_, channels, h, w] = info.shape.as_slice() else {
        return Err(invalid());
    };
    if channels.as_const() != Some(3) || info.dtype != DataType::Float32 {
        return Err(invalid());
    }
    let dim = |n: Option<i64>| {
        n.and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0 && x <= 65536)
            .ok_or_else(invalid)
    };
    let (h, w) = (dim(h.as_const())?, dim(w.as_const())?);
    if !(1..=65536).contains(&edge) {
        return Err(invalid());
    }
    let size = |n: usize| {
        n.checked_mul(edge)
            .map(|v| v / h.min(w))
            .ok_or_else(invalid)
    };
    let x = op.onnx("Mul", &[image.into(), 255f32.into()], &[])?;
    let x = op.unary("Round", &x)?;
    let x = op.cast(&x, DataType::Int32)?;
    let x = resample(op, &x, w, size(w)?, edge)?;
    let x = op.transpose(&x, &[0, 1, 3, 2])?;
    let x = resample(op, &x, h, size(h)?, edge)?;
    let x = op.transpose(&x, &[0, 1, 3, 2])?;
    let x = op.cast(&x, DataType::Float32)?;
    op.onnx("Div", &[(&x).into(), 255f32.into()], &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;
    #[test]
    fn rgb8_matches_pillow_bicubic_at_crop_and_image_boundaries() {
        // Pillow 13.0.0 Image.Resampling.BICUBIC on HWC bytes, followed by center crop.
        for (h, w, expected) in [
            (
                5,
                9,
                [
                    47, 87, 127, 166, 75, 115, 155, 201, 105, 145, 184, 244, 133, 173, 222, 189,
                    162, 206, 176, 22, 190, 245, 38, 50, 232, 158, 47, 82, 160, 26, 68, 112, 12,
                    61, 101, 141, 44, 89, 129, 168, 79, 119, 159, 208, 107, 147, 187, 243,
                ],
            ),
            (
                2,
                3,
                [
                    0, 14, 32, 49, 24, 41, 59, 76, 79, 96, 114, 131, 106, 123, 141, 158, 205, 222,
                    240, 255, 157, 174, 192, 209, 62, 79, 97, 114, 14, 31, 49, 66, 112, 128, 153,
                    183, 142, 161, 163, 149, 199, 226, 185, 82, 229, 255, 195, 48,
                ],
            ),
            (
                7,
                4,
                [
                    124, 155, 186, 217, 248, 23, 54, 85, 116, 147, 178, 209, 240, 15, 46, 77, 224,
                    255, 30, 61, 92, 123, 154, 185, 216, 247, 22, 53, 84, 115, 146, 177, 68, 99,
                    130, 161, 192, 223, 254, 29, 60, 91, 122, 153, 184, 215, 246, 21,
                ],
            ),
        ] {
            let mut g = GraphBuilder::new(Limits {
                max_nodes: 128,
                max_inline_bytes: 8192,
            });
            let x = g
                .input(
                    "image",
                    DataType::Float32,
                    vec![1.into(), 3.into(), h.into(), w.into()],
                )
                .unwrap();
            let y = bicubic_rgb_crop(&mut g.ops(), &x, 4).unwrap();
            g.output("pixels", &y).unwrap();
            let mut session = InferenceSession::builder()
                .model_graph(
                    g.finish().unwrap(),
                    Arc::new(nxrt_loader::WeightStore::new()),
                )
                .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
                .build()
                .unwrap();
            let data = (0..3 * h * w)
                .map(|i| ((i * 31) % 256) as f32 / 255.)
                .collect::<Vec<_>>();
            let x = Tensor::from_f32(&[1, 3, h, w], &data).unwrap();
            let out = session.run(&[("image", &x)]).unwrap();
            assert_eq!(out[0].shape, [1, 3, 4, 4]);
            assert_eq!(
                out[0]
                    .to_vec_f32()
                    .iter()
                    .map(|v| (v * 255.).round() as i32)
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}
