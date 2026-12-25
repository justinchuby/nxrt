//! Fixed-grid convolutional patches with a learned class token and positions.
use super::expand_extra_tokens;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, OpBuilder, Parameter, Value},
    component::TensorBinding,
    models::{grid_rotary_vision::round_source, spatial_conv::SpatialProjection},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::{collections::BTreeMap, num::NonZeroUsize};

pub struct RasterPatchStem {
    pub image_size: NonZeroUsize,
    pub channels: usize,
    pub hidden: usize,
    pub dtype: DataType,
    pub projection: SpatialProjection,
    pub tensors: BTreeMap<String, TensorBinding>,
    pub class_token: Parameter,
    pub positions: Parameter,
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
        let stride = self.projection.stride;
        let image = self.image_size.get();
        let h = i64::try_from(self.hidden).map_err(|_| invalid())?;
        if stride == 0
            || !image.is_multiple_of(stride)
            || self.projection.groups != 1
            || self.projection.padding != 0
            || h == 0
            || self.channels == 0
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid());
        }
        let tokens = (image / stride)
            .checked_pow(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(invalid)?;
        if self.class_token.binding().logical_shape != [1, 1, self.hidden]
            || self.positions.binding().logical_shape != [1, tokens, self.hidden]
            || self
                .tensors
                .get(&self.projection.weight)
                .is_none_or(|w| w.logical_shape != [self.hidden, self.channels, stride, stride])
        {
            return Err(invalid());
        }
        let input = round_source(op, input, self.dtype)?;
        let (x, _) = self
            .projection
            .forward(op, &self.tensors, &input, self.channels)?;
        let x = round_source(op, x, self.dtype)?;
        let x = op.reshape_to(&x, &[0, h, -1])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let cls = expand_extra_tokens(op, &self.class_token, &x, 1, h)?;
        let x = op.onnx(
            "Concat",
            &[(&cls).into(), (&x).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let pos = read_parameter(op, &self.positions, DataType::Float32)?;
        let x = op.add(&x, &pos)?;
        op.cast(&x, self.dtype)
    }
}
