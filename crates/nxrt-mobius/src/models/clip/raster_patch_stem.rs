//! Fixed-grid convolutional patches with a learned class token and positions.
use super::expand_extra_tokens;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::{LayerNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct RasterPatchStem {
    pub image_size: NonZeroUsize,
    pub channels: usize,
    pub hidden: usize,
    pub dtype: DataType,
    pub patch_size: NonZeroUsize,
    pub patch_weight: Parameter,
    pub patch_bias: Option<Parameter>,
    pub class_token: Option<Parameter>,
    pub positions: Parameter,
    pub pre_norm: Option<LayerNorm>,
}

impl RasterPatchStem {
    /// Accept normalized Float32 NCHW tiles at the checkpoint's training resolution.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let tiles = graph.symbol("tiles")?;
        let image = self.image_size.get();
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![tiles, self.channels.into(), image.into(), image.into()],
        )?;
        let x = self.forward(&mut graph.ops(), input)?;
        graph.output("patch_embeddings", &x)?;
        graph.finish()
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "raster patch stem requires original disjoint convolution, class and position shapes in Float32 or BFloat16".into(),
        )
        };
        let stride = self.patch_size.get();
        let image = self.image_size.get();
        let h = i64::try_from(self.hidden).map_err(|_| invalid())?;
        if !image.is_multiple_of(stride)
            || h == 0
            || self.channels == 0
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid());
        }
        let tokens = (image / stride)
            .checked_pow(2)
            .and_then(|n| n.checked_add(usize::from(self.class_token.is_some())))
            .ok_or_else(invalid)?;
        let positions = self.positions.binding().logical_shape.as_slice();
        if self
            .class_token
            .as_ref()
            .is_some_and(|p| p.binding().logical_shape != [1, 1, self.hidden])
            || (positions != [1, tokens, self.hidden] && positions != [tokens, self.hidden])
            || self.patch_weight.binding().logical_shape
                != [self.hidden, self.channels, stride, stride]
            || self
                .patch_bias
                .as_ref()
                .is_some_and(|p| p.binding().logical_shape != [self.hidden])
        {
            return Err(invalid());
        }
        let input = round_source(op, input, self.dtype)?;
        let weight = read_parameter(op, &self.patch_weight, DataType::Float32)?;
        let bias = self
            .patch_bias
            .as_ref()
            .map(|p| read_parameter(op, p, DataType::Float32))
            .transpose()?;
        let mut inputs = vec![(&input).into(), (&weight).into()];
        if let Some(bias) = &bias {
            inputs.push(bias.into());
        }
        let stride = i64::try_from(stride).map_err(|_| invalid())?;
        let x = op.onnx(
            "Conv",
            &inputs,
            &[("strides", Attribute::Ints(vec![stride; 2]))],
        )?;
        let x = round_source(op, x, self.dtype)?;
        let x = op.reshape_to(&x, &[0, h, -1])?;
        let mut x = op.transpose(&x, &[0, 2, 1])?;
        if let Some(class_token) = &self.class_token {
            let cls = expand_extra_tokens(op, class_token, &x, 1, h)?;
            x = op.onnx(
                "Concat",
                &[(&cls).into(), (&x).into()],
                &[("axis", Attribute::Int(1))],
            )?;
        }
        let pos = read_parameter(op, &self.positions, DataType::Float32)?;
        let mut x = op.add(&x, &pos)?;
        if let Some(norm) = &self.pre_norm {
            x = round_source(op, x, self.dtype)?;
            x = norm.forward(op, x)?;
        }
        op.cast(&x, self.dtype)
    }
}
