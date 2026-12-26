//! Spatial upsampling and heatmap projection over a patch encoder.

use super::{
    patch_token_encoder::{dim, invalid},
    tapped_patch_encoder::TappedPatchEncoder,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub enum HeatmapUpsampling {
    Bilinear(NonZeroUsize),
    Transposed(Box<[TransposedHeatmapStage; 2]>),
}

pub struct TransposedHeatmapStage {
    pub weight: Parameter,
    /// BatchNorm scale, bias, running mean, and running variance.
    pub norm: [Parameter; 4],
}

pub struct HeatmapDecoder {
    pub upsampling: HeatmapUpsampling,
    pub weight: Parameter,
    pub bias: Parameter,
}

impl HeatmapDecoder {
    pub fn build(&self, encoder: &TappedPatchEncoder, limits: Limits) -> Result<Graph> {
        let [outputs] = self.bias.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "heatmap bias must have one element per output joint",
            ));
        };
        dim(*outputs)?;
        let shape = encoder.stem.grid.grid_shape();
        let mut graph = GraphBuilder::new(limits);
        let (pixels, dataset) = encoder.inputs(&mut graph)?;
        let mut op = graph.ops();
        let features = encoder.forward(&mut op, &pixels, dataset.as_ref())?;
        let final_map = features
            .last()
            .ok_or_else(|| invalid("heatmap requires an encoder feature tap"))?;
        let x = op.transpose(final_map, &[0, 2, 1])?;
        let x = op.reshape_to(
            &x,
            &[0, dim(encoder.width)?, dim(shape[0])?, dim(shape[1])?],
        )?;
        let (x, width, kernel, padding) = match &self.upsampling {
            HeatmapUpsampling::Bilinear(scale) => {
                (bilinear(&mut op, &x, shape, *scale)?, encoder.width, 3, 1)
            }
            HeatmapUpsampling::Transposed(stages) => {
                let (x, width) = stages[0].forward(&mut op, &x, encoder.width)?;
                let (x, width) = stages[1].forward(&mut op, &x, width)?;
                (x, width, 1, 0)
            }
        };
        if self.weight.binding().logical_shape != [*outputs, width, kernel, kernel] {
            return Err(invalid(format!(
                "heatmap projection requires [{outputs}, {width}, {kernel}, {kernel}] weights"
            )));
        }
        let weight = read_parameter(&mut op, &self.weight, DataType::Float32)?;
        let bias = read_parameter(&mut op, &self.bias, DataType::Float32)?;
        let heatmaps = op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[("pads", Attribute::Ints(vec![padding; 4]))],
        )?;
        graph.output("heatmaps", &heatmaps)?;
        graph.finish()
    }
}

fn bilinear(
    op: &mut OpBuilder<'_>,
    x: &Value,
    shape: [usize; 2],
    scale: NonZeroUsize,
) -> Result<Value> {
    let resize = |n: usize| {
        n.checked_mul(scale.get())
            .ok_or_else(|| invalid("heatmap scale exceeds spatial dimension limits"))
            .and_then(dim)
    };
    let sizes = [resize(shape[0])?, resize(shape[1])?];
    let x = op.unary("Relu", x)?;
    op.onnx(
        "Resize",
        &[
            (&x).into(),
            Input::Missing,
            Input::Missing,
            Input::Ints(&sizes),
        ],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"linear".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"half_pixel".to_vec()),
            ),
        ],
    )
}

impl TransposedHeatmapStage {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, input: usize) -> Result<(Value, usize)> {
        let [stored_input, output, 4, 4] = *self.weight.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "heatmap transpose convolution requires [input, output, 4, 4] storage",
            ));
        };
        dim(output)?;
        if stored_input != input
            || self
                .norm
                .iter()
                .any(|p| p.binding().logical_shape != [output])
        {
            return Err(invalid(
                "heatmap transpose convolution and BatchNorm channels disagree",
            ));
        }
        let dtype = DataType::Float32;
        let weight = read_parameter(op, &self.weight, dtype)?;
        let x = op.onnx(
            "ConvTranspose",
            &[x.into(), (&weight).into()],
            &[
                ("strides", Attribute::Ints(vec![2; 2])),
                ("pads", Attribute::Ints(vec![1; 4])),
            ],
        )?;
        let norm = self
            .norm
            .iter()
            .map(|p| read_parameter(op, p, dtype))
            .collect::<Result<Vec<_>>>()?;
        let inputs = std::iter::once(&x)
            .chain(&norm)
            .map(Input::Value)
            .collect::<Vec<_>>();
        let x = op.onnx(
            "BatchNormalization",
            &inputs,
            &[("epsilon", Attribute::Float(1e-5))],
        )?;
        Ok((op.unary("Relu", &x)?, output))
    }
}
