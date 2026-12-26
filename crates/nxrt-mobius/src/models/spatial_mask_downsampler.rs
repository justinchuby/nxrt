//! Project a one-channel mask through strided convolutional stages.

use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub(super) fn resize_mask(op: &mut OpBuilder<'_>, x: &Value, size: [i64; 2]) -> Result<Value> {
    op.onnx(
        "Resize",
        &[x.into(), Input::Missing, Input::Missing, Input::Ints(&size)],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"linear".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"half_pixel".to_vec()),
            ),
            ("antialias", Attribute::Int(1)),
            ("exclude_outside", Attribute::Int(1)),
        ],
    )
}

pub struct SpatialMaskDownsampler {
    pub stages: Vec<([Parameter; 2], LayerNorm)>,
    pub stride: NonZeroUsize,
    pub padding: usize,
    pub activation: Activation,
    pub projection: [Parameter; 2],
}

impl SpatialMaskDownsampler {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_mask_downsampler");
        let batch = graph.symbol("batch")?;
        let h = graph.symbol("mask_height")?;
        let w = graph.symbol("mask_width")?;
        let mask = graph.input(
            "memory_masks",
            DataType::Float32,
            vec![batch, 1.into(), h, w],
        )?;
        let mask = self.forward(&mut graph.ops(), mask)?;
        graph.output("mask_features", &mask)?;
        graph.finish()
    }

    pub(crate) fn forward(&self, op: &mut OpBuilder<'_>, mut mask: Value) -> Result<Value> {
        let stride = i64::try_from(self.stride.get()).map_err(|_| {
            crate::MobiusError::InvalidArgument("mask downsampler stride exceeds ONNX Int64".into())
        })?;
        let padding = i64::try_from(self.padding).map_err(|_| {
            crate::MobiusError::InvalidArgument(
                "mask downsampler padding exceeds ONNX Int64".into(),
            )
        })?;
        for (index, (conv, norm)) in self.stages.iter().enumerate() {
            mask = op.with_scope(format!("stages/{index}"), |op| {
                let x = convolution(op, &mask, conv, stride, padding, 1)?;
                let x = op.transpose(&x, &[0, 2, 3, 1])?;
                let x = norm.forward(op, x)?;
                let x = self.activation.forward(op, x)?;
                op.transpose(&x, &[0, 3, 1, 2])
            })?;
        }
        convolution(op, &mask, &self.projection, 1, 0, 1)
    }
}

pub(super) fn convolution(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [weight, bias]: &[Parameter; 2],
    stride: i64,
    padding: i64,
    groups: i64,
) -> Result<Value> {
    let weight = read_parameter(op, weight, DataType::Float32)?;
    let bias = read_parameter(op, bias, DataType::Float32)?;
    op.onnx(
        "Conv",
        &[x.into(), (&weight).into(), (&bias).into()],
        &[
            ("strides", Attribute::Ints(vec![stride; 2])),
            ("pads", Attribute::Ints(vec![padding; 4])),
            ("group", Attribute::Int(groups)),
        ],
    )
}
