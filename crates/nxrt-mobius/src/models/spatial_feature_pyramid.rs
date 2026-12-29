//! Independent spatial scales and normalized sine positions over a patch tower.

use super::{absolute_seq2seq::unsqueeze, tiled_patch_transformer::TiledPatchTransformer};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

pub(super) fn channels_last(op: &mut OpBuilder<'_>, image: &Value) -> Result<Value> {
    op.memo_value(image, b"spatial/channels_last".to_vec(), |op| {
        op.transpose(image, &[0, 2, 3, 1])
    })
}

pub struct PyramidConvolution {
    pub weight: Parameter,
    pub bias: Parameter,
}

pub enum PyramidScale {
    Half,
    Identity,
    Double(PyramidConvolution),
    Quadruple(Box<[PyramidConvolution; 2]>),
}

pub struct PyramidLevel {
    pub scale: PyramidScale,
    pub projection: [PyramidConvolution; 2],
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("spatial feature pyramid: {message}"))
}

fn dim(n: usize) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("use nonzero channel and spatial extents within Int64"))
}

impl PyramidConvolution {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        transposed: bool,
        pads: i64,
    ) -> Result<Value> {
        self.strided(op, x, transposed, pads, if transposed { 2 } else { 1 })
    }

    pub(crate) fn strided(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        transposed: bool,
        pads: i64,
        stride: i64,
    ) -> Result<Value> {
        let weight = read_parameter(op, &self.weight, DataType::Float32)?;
        let bias = read_parameter(op, &self.bias, DataType::Float32)?;
        let name = if transposed { "ConvTranspose" } else { "Conv" };
        op.onnx(
            name,
            &[x.into(), (&weight).into(), (&bias).into()],
            &[
                ("pads", Attribute::Ints(vec![pads; 4])),
                ("strides", Attribute::Ints(vec![stride; 2])),
            ],
        )
    }
}

impl PyramidLevel {
    pub fn output_side(&self, side: usize) -> Result<usize> {
        match self.scale {
            PyramidScale::Half => {
                dim(side / 2)?;
                Ok(side / 2)
            }
            PyramidScale::Identity => {
                dim(side)?;
                Ok(side)
            }
            PyramidScale::Double(_) => scaled_side(side, 2),
            PyramidScale::Quadruple(_) => scaled_side(side, 4),
        }
    }

    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let x = match &self.scale {
            PyramidScale::Half => op.onnx(
                "MaxPool",
                &[x.into()],
                &[
                    ("kernel_shape", Attribute::Ints(vec![2; 2])),
                    ("strides", Attribute::Ints(vec![2; 2])),
                ],
            )?,
            PyramidScale::Identity => x.clone(),
            PyramidScale::Double(layer) => layer.forward(op, x, true, 0)?,
            PyramidScale::Quadruple(layers) => {
                let x = layers[0].forward(op, x, true, 0)?;
                let x = Activation::GeluErf.forward(op, x)?;
                layers[1].forward(op, &x, true, 0)?
            }
        };
        let x = self.projection[0].forward(op, &x, false, 0)?;
        self.projection[1].forward(op, &x, false, 1)
    }
}

fn scaled_side(side: usize, factor: usize) -> Result<usize> {
    let n = side
        .checked_mul(factor)
        .ok_or_else(|| invalid("reduce the input image or upsampling scale"))?;
    dim(n)?;
    Ok(n)
}

pub fn build(
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel],
    width: usize,
    limits: Limits,
) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    let pixels = tower.input(&mut graph)?;
    let (hidden, pyramid) = forward(&mut graph.ops(), tower, levels, width, &pixels)?;
    graph.output("last_hidden_state", &hidden)?;
    for (i, (feature, position)) in pyramid.into_iter().enumerate() {
        graph.output(&format!("fpn_hidden_states.{i}"), &feature)?;
        graph.output(&format!("fpn_position_encoding.{i}"), &position)?;
    }
    graph.finish()
}

pub fn build_tracking_features(
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel],
    width: usize,
    limits: Limits,
) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("spatial_tracking_features");
    let pixels = tower.input(&mut graph)?;
    let mut op = graph.ops();
    let (_, features) = forward_features(&mut op, tower, levels, width, &pixels)?;
    let [(fine, fine_side), (middle, middle_side), (coarse, side)] =
        <[_; 3]>::try_from(features).map_err(|_| invalid("tracking needs three feature maps"))?;
    if side.checked_mul(4) != Some(fine_side) || side.checked_mul(2) != Some(middle_side) {
        return Err(invalid(
            "tracking feature maps must have 4x, 2x, and 1x the coarse side",
        ));
    }
    let positions = sine_positions(&mut op, &coarse, [side; 2], width)?;
    let raster = |op: &mut OpBuilder<'_>, x| {
        let x = op.reshape_to(x, &[0, 0, -1])?;
        op.transpose(&x, &[2, 0, 1])
    };
    let rows = raster(&mut op, &coarse)?;
    let positions = raster(&mut op, &positions)?;
    graph.output("high_res_features.0", &fine)?;
    graph.output("high_res_features.1", &middle)?;
    graph.output("image_embeddings", &coarse)?;
    graph.output("vision_features", &rows)?;
    graph.output("vision_positions", &positions)?;
    graph.finish()
}

pub(super) fn forward(
    op: &mut OpBuilder<'_>,
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel],
    width: usize,
    pixels: &Value,
) -> Result<(Value, Vec<(Value, Value)>)> {
    let (hidden, features) = forward_features(op, tower, levels, width, pixels)?;
    let pyramid = features
        .into_iter()
        .enumerate()
        .map(|(i, (feature, side))| {
            let position = op.with_scope(format!("pyramid/{i}/positions"), |op| {
                sine_positions(op, &feature, [side; 2], width)
            })?;
            Ok((feature, position))
        })
        .collect::<Result<_>>()?;
    Ok((hidden, pyramid))
}

pub(super) fn forward_features(
    op: &mut OpBuilder<'_>,
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel],
    width: usize,
    pixels: &Value,
) -> Result<(Value, Vec<(Value, usize)>)> {
    let [_, h, w] = tower.stem.image;
    let p = tower.stem.patch.get();
    if h != w || width == 0 || !width.is_multiple_of(4) || levels.is_empty() {
        return Err(invalid(
            "use a square image, at least one level, and positive position width divisible by four",
        ));
    }
    let side = h / p;
    let side_i64 = dim(side)?;
    let hidden = tower.forward(op, pixels)?;
    let spatial = op.transpose(&hidden, &[0, 2, 1])?;
    let spatial = op.reshape_to(&spatial, &[0, 0, side_i64, side_i64])?;
    let pyramid = levels
        .iter()
        .enumerate()
        .map(|(i, level)| {
            op.with_scope(format!("pyramid/{i}"), |op| {
                let side = level.output_side(side)?;
                Ok((level.forward(op, &spatial)?, side))
            })
        })
        .collect::<Result<_>>()?;
    Ok((hidden, pyramid))
}

pub(super) fn sine_positions(
    op: &mut OpBuilder<'_>,
    feature: &Value,
    [height, width]: [usize; 2],
    channels: usize,
) -> Result<Value> {
    if channels == 0 || !channels.is_multiple_of(4) {
        return Err(invalid(
            "use a positive sine position width divisible by four",
        ));
    }
    let half = channels / 2;
    let y_axis = sine_axis(op, height, half)?;
    let x_axis = if height == width {
        y_axis.clone()
    } else {
        sine_axis(op, width, half)?
    };
    let y = unsqueeze(op, &y_axis, &[2])?;
    let x = unsqueeze(op, &x_axis, &[1])?;
    let dims = [dim(half)?, dim(height)?, dim(width)?];
    let y = if width == 1 {
        y
    } else {
        op.onnx("Expand", &[(&y).into(), Input::Ints(&dims)], &[])?
    };
    let x = if height == 1 {
        x
    } else {
        op.onnx("Expand", &[(&x).into(), Input::Ints(&dims)], &[])?
    };
    let pos = op.onnx(
        "Concat",
        &[(&y).into(), (&x).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let shape = op.shape(feature)?;
    op.onnx("Expand", &[(&pos).into(), (&shape).into()], &[])
}

fn sine_axis(op: &mut OpBuilder<'_>, side: usize, half: usize) -> Result<Value> {
    let bytes = half
        .checked_mul(side)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            invalid("reduce positional width or spatial scale to fit the inline budget")
        })?;
    op.check_inline_budget(bytes)?;
    let mut table = Vec::with_capacity(bytes);
    for c in 0..half {
        let scale = 10_000_f32.powf((2 * (c / 2)) as f32 / half as f32);
        for i in 0..side {
            let phase = ((i + 1) as f32 / (side as f32 + 1e-6)) * std::f32::consts::TAU / scale;
            let position = if c.is_multiple_of(2) {
                phase.sin()
            } else {
                phase.cos()
            };
            table.extend(position.to_le_bytes());
        }
    }
    op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![half, side],
        table,
    ))
}
