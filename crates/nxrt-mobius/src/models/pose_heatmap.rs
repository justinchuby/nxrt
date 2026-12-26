//! Bilinear spatial upsampling and heatmap projection over a patch encoder.

use super::{
    patch_token_encoder::{dim, invalid},
    tapped_patch_encoder::TappedPatchEncoder,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Parameter},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct BilinearHeatmap {
    pub scale: NonZeroUsize,
    pub weight: Parameter,
    pub bias: Parameter,
}

impl BilinearHeatmap {
    pub fn build(&self, encoder: &TappedPatchEncoder, limits: Limits) -> Result<Graph> {
        let [outputs] = self.bias.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "heatmap bias must have one element per output joint",
            ));
        };
        dim(*outputs)?;
        if self.weight.binding().logical_shape != [*outputs, encoder.width, 3, 3] {
            return Err(invalid(
                "bilinear heatmap projection requires [joints, patch_width, 3, 3] weights",
            ));
        }
        let shape = encoder.stem.grid.grid_shape();
        let resize = |n: usize| {
            n.checked_mul(self.scale.get())
                .ok_or_else(|| invalid("heatmap scale exceeds spatial dimension limits"))
                .and_then(dim)
        };
        let sizes = [resize(shape[0])?, resize(shape[1])?];
        let mut graph = GraphBuilder::new(limits);
        let pixels = encoder.stem.input(&mut graph)?;
        let mut op = graph.ops();
        let features = encoder.forward(&mut op, &pixels)?;
        let final_map = features
            .last()
            .ok_or_else(|| invalid("heatmap requires an encoder feature tap"))?;
        let x = op.transpose(final_map, &[0, 2, 1])?;
        let x = op.reshape_to(
            &x,
            &[0, dim(encoder.width)?, dim(shape[0])?, dim(shape[1])?],
        )?;
        let x = op.unary("Relu", &x)?;
        let x = op.onnx(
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
        )?;
        let weight = read_parameter(&mut op, &self.weight, DataType::Float32)?;
        let bias = read_parameter(&mut op, &self.bias, DataType::Float32)?;
        let heatmaps = op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[("pads", Attribute::Ints(vec![1; 4]))],
        )?;
        graph.output("heatmaps", &heatmaps)?;
        graph.finish()
    }
}
