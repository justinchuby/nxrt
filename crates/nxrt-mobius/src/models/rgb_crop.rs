//! Antialiased RGB8 bicubic resize followed by a square center crop.
use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};

/// Maximum supported source axis or square crop side in pixels.
pub const MAX_SIDE: usize = 65536;
const UNIT: i32 = 1 << 22;
fn invalid() -> MobiusError {
    MobiusError::InvalidArgument(
        "expected positive RGB dimensions fitting the bicubic crop and graph limits".into(),
    )
}

const INNER: [f64; 4] = [1.5, -2.5, 0., 1.];
const OUTER: [f64; 4] = [-0.5, 2.5, -4., 2.];

fn cubic(x: f64) -> f64 {
    let u = x.abs();
    if u >= 2. {
        return 0.;
    }
    let [a, b, c, d] = if u < 1. { INNER } else { OUTER };
    ((a * u + b) * u + c) * u + d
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
fn fixed_pass(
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
    apply(op, x, &index, &weight)
}

fn apply(op: &mut OpBuilder<'_>, x: &Value, index: &Value, weight: &Value) -> Result<Value> {
    let samples = op.onnx(
        "Gather",
        &[x.into(), index.into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let products = op.mul(&samples, weight)?;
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

// Match the fixed table builder's f64 arithmetic. Only the small separable
// coefficient tables use double precision. Pixels remain integer throughout.
fn double(op: &mut OpBuilder<'_>, x: f64) -> Result<Value> {
    op.constant(&TensorData::from_raw(
        DataType::Float64,
        vec![],
        x.to_le_bytes().to_vec(),
    ))
}

fn dynamic_table(
    op: &mut OpBuilder<'_>,
    source: &Value,
    shortest: &Value,
    edge: i64,
) -> Result<(Value, Value)> {
    let size = op.onnx("Mul", &[source.into(), edge.into()], &[])?;
    let resized = op.div(&size, shortest)?;
    let excess = op.onnx("Sub", &[(&resized).into(), edge.into()], &[])?;
    let offset = op.onnx("Div", &[(&excess).into(), Input::I64(2)], &[])?;
    let extent = op.literal_value(Input::I64(edge))?;
    let positions = op.memo_value(&extent, b"crop.positions".to_vec(), |op| {
        op.onnx(
            "Range",
            &[Input::I64(0), (&extent).into(), Input::I64(1)],
            &[],
        )
    })?;
    let positions = op.add(&positions, &offset)?;
    let positions = op.reshape_to(&positions, &[edge, 1])?;
    let positions = op.cast(&positions, DataType::Float64)?;
    let size = op.cast(source, DataType::Float64)?;
    let resized = op.cast(&resized, DataType::Float64)?;
    let scale = op.div(&size, &resized)?;
    let half = double(op, 0.5)?;
    let one = double(op, 1.)?;
    let two = double(op, 2.)?;
    let zero = double(op, 0.)?;
    let filter = op.onnx("Max", &[(&scale).into(), (&one).into()], &[])?;
    let radius = op.mul(&two, &filter)?;
    let center = op.add(&positions, &half)?;
    let center = op.mul(&center, &scale)?;
    let start = op.sub(&center, &radius)?;
    let start = op.add(&start, &half)?;
    let start = op.cast(&start, DataType::Int64)?;
    let start = op.onnx("Max", &[(&start).into(), Input::I64(0)], &[])?;
    let end = op.add(&center, &radius)?;
    let end = op.add(&end, &half)?;
    let end = op.cast(&end, DataType::Int64)?;
    let end = op.onnx("Min", &[(&end).into(), source.into()], &[])?;
    let lengths = op.sub(&end, &start)?;
    let taps = op.onnx(
        "ReduceMax",
        &[(&lengths).into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let taps = op.onnx(
        "Range",
        &[Input::I64(0), (&taps).into(), Input::I64(1)],
        &[],
    )?;
    let index = op.add(&start, &taps)?;
    let valid = op.onnx("Less", &[(&index).into(), (&end).into()], &[])?;
    let index = op.onnx(
        "Where",
        &[(&valid).into(), (&index).into(), (&start).into()],
        &[],
    )?;
    let j = op.cast(&index, DataType::Float64)?;
    let j = op.add(&j, &half)?;
    let distance = op.sub(&j, &center)?;
    let distance = op.div(&distance, &filter)?;
    let u = op.unary("Abs", &distance)?;
    let polynomial = |op: &mut OpBuilder<'_>, coefficients: [f64; 4]| -> Result<Value> {
        let mut result = double(op, coefficients[0])?;
        for coefficient in &coefficients[1..] {
            result = op.mul(&result, &u)?;
            if *coefficient != 0. {
                let term = double(op, *coefficient)?;
                result = op.add(&result, &term)?;
            }
        }
        Ok(result)
    };
    let inner = polynomial(op, INNER)?;
    let outer = polynomial(op, OUTER)?;
    let near = op.onnx("Less", &[(&u).into(), (&one).into()], &[])?;
    let inside = op.onnx("Less", &[(&u).into(), (&two).into()], &[])?;
    let inside = op.onnx("And", &[(&valid).into(), (&inside).into()], &[])?;
    let coeff = op.onnx(
        "Where",
        &[(&near).into(), (&inner).into(), (&outer).into()],
        &[],
    )?;
    let coeff = op.onnx(
        "Where",
        &[(&inside).into(), (&coeff).into(), (&zero).into()],
        &[],
    )?;
    let sum = op.onnx(
        "ReduceSum",
        &[(&coeff).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let weight = op.div(&coeff, &sum)?;
    let unit = double(op, f64::from(UNIT))?;
    let weight = op.mul(&weight, &unit)?;
    // Cast truncates toward zero. Add a signed half to round ties away from zero.
    let negative = op.onnx("Less", &[(&weight).into(), (&zero).into()], &[])?;
    let minus = double(op, -0.5)?;
    let adjust = op.onnx(
        "Where",
        &[(&negative).into(), (&minus).into(), (&half).into()],
        &[],
    )?;
    let weight = op.add(&weight, &adjust)?;
    let weight = op.cast(&weight, DataType::Int32)?;
    Ok((index, weight))
}

fn quantize(op: &mut OpBuilder<'_>, image: &Value) -> Result<Value> {
    let x = op.onnx("Mul", &[image.into(), 255f32.into()], &[])?;
    let x = op.unary("Round", &x)?;
    op.cast(&x, DataType::Int32)
}

// Restrict both axes to the filter footprint before quantizing or gathering.
// A tall portrait must not allocate height * edge horizontal results.
fn support(op: &mut OpBuilder<'_>, indices: &Value) -> Result<(Value, Value, Value)> {
    let first = op.onnx(
        "ReduceMin",
        &[indices.into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let last = op.onnx(
        "ReduceMax",
        &[indices.into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let end = op.onnx("Add", &[(&last).into(), Input::I64(1)], &[])?;
    Ok((
        op.sub(indices, &first)?,
        op.reshape_to(&first, &[1])?,
        op.reshape_to(&end, &[1])?,
    ))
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
    let dim = |n: i64| {
        usize::try_from(n)
            .ok()
            .filter(|&x| x > 0 && x <= MAX_SIDE)
            .ok_or_else(invalid)
    };
    let hw = h.as_const().zip(w.as_const());
    if !(1..=MAX_SIDE).contains(&edge) {
        return Err(invalid());
    }
    let x = if let Some((h, w)) = hw {
        let (h, w) = (dim(h)?, dim(w)?);
        let size = |n: usize| {
            n.checked_mul(edge)
                .map(|v| v / h.min(w))
                .ok_or_else(invalid)
        };
        let x = quantize(op, image)?;
        let x = fixed_pass(op, &x, w, size(w)?, edge)?;
        let height = size(h)?;
        if h == edge && height == edge {
            x
        } else {
            let x = op.transpose(&x, &[0, 1, 3, 2])?;
            let x = fixed_pass(op, &x, h, height, edge)?;
            op.transpose(&x, &[0, 1, 3, 2])?
        }
    } else {
        let shape = op.shape(image)?;
        let h = op.onnx("Gather", &[(&shape).into(), Input::I64(2)], &[])?;
        let w = op.onnx("Gather", &[(&shape).into(), Input::I64(3)], &[])?;
        let shortest = op.onnx("Min", &[(&h).into(), (&w).into()], &[])?;
        let edge = edge as i64;
        let (columns, horizontal) = dynamic_table(op, &w, &shortest, edge)?;
        let (rows, vertical) = dynamic_table(op, &h, &shortest, edge)?;
        let (rows, top, bottom) = support(op, &rows)?;
        let (columns, left, right) = support(op, &columns)?;
        let axis = [("axis", Attribute::Int(0))];
        let start = op.onnx("Concat", &[(&top).into(), (&left).into()], &axis)?;
        let end = op.onnx("Concat", &[(&bottom).into(), (&right).into()], &axis)?;
        let crop = op.onnx(
            "Slice",
            &[
                image.into(),
                (&start).into(),
                (&end).into(),
                Input::Ints(&[2, 3]),
            ],
            &[],
        )?;
        let x = quantize(op, &crop)?;
        let x = apply(op, &x, &columns, &horizontal)?;
        let x = op.transpose(&x, &[0, 1, 3, 2])?;
        let x = apply(op, &x, &rows, &vertical)?;
        let x = op.reshape_to(&x, &[-1, 3, edge, edge])?;
        op.transpose(&x, &[0, 1, 3, 2])?
    };
    let x = op.cast(&x, DataType::Float32)?;
    op.onnx("Div", &[(&x).into(), 255f32.into()], &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;
    fn session(edge: usize, fixed: Option<(usize, usize)>) -> InferenceSession {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 256,
            max_inline_bytes: 131072,
        });
        let shape = if let Some((h, w)) = fixed {
            vec![1.into(), 3.into(), h.into(), w.into()]
        } else {
            vec![
                1.into(),
                3.into(),
                g.symbol("h").unwrap(),
                g.symbol("w").unwrap(),
            ]
        };
        let x = g.input("image", DataType::Float32, shape).unwrap();
        let y = bicubic_rgb_crop(&mut g.ops(), &x, edge).unwrap();
        g.output("pixels", &y).unwrap();
        InferenceSession::builder()
            .model_graph(
                g.finish().unwrap(),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
    }

    fn pixels(session: &mut InferenceSession, h: usize, w: usize, edge: usize) -> Vec<u8> {
        let data = (0..3 * h * w)
            .map(|i| ((i * 31) % 256) as f32 / 255.)
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&[1, 3, h, w], &data).unwrap();
        let out = session.run(&[("image", &x)]).unwrap();
        assert_eq!(out[0].shape, [1, 3, edge, edge]);
        out[0]
            .to_vec_f32()
            .iter()
            .map(|v| (v * 255.).round() as u8)
            .collect()
    }

    #[test]
    fn rgb8_matches_pillow_bicubic_at_crop_and_image_boundaries() {
        // Pillow 13.0.0 Image.Resampling.BICUBIC on HWC bytes, followed by center crop.
        let mut dynamic = session(4, None);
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
            assert_eq!(pixels(&mut dynamic, h, w, 4), expected);
            assert_eq!(pixels(&mut session(4, Some((h, w))), h, w, 4), expected);
        }
    }

    #[test]
    fn one_checker_crop_reuses_realistic_and_extreme_grids() {
        let mut dynamic = session(224, None);
        // Weighted CHW byte sums from Pillow 13.0.0, plus full fixed-graph parity.
        for (h, w, checksum) in [
            (512, 768, 1444392870144u64),
            (769, 511, 1444494787367),
            (224, 224, 1444506728448),
            (225, 227, 1444534767944),
        ] {
            let actual = pixels(&mut dynamic, h, w, 224);
            let expected = pixels(&mut session(224, Some((h, w))), h, w, 224);
            assert_eq!(
                actual.iter().zip(&expected).position(|(a, b)| a != b),
                None,
                "{h}x{w}"
            );
            assert_eq!(
                actual
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u64 + 1) * u64::from(v))
                    .sum::<u64>(),
                checksum,
                "{h}x{w}"
            );
        }
        for (h, w) in [(MAX_SIDE, 1), (1, MAX_SIDE)] {
            let actual = pixels(&mut dynamic, h, w, 224);
            assert_eq!(actual.len(), 3 * 224 * 224);
            assert!(actual.iter().any(|&v| v != 0));
        }
    }
}
