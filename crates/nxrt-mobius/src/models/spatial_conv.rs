//! Original biased convolution parameters shared by spatial model trunks.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct SpatialProjection {
    pub weight: String,
    pub bias: String,
    pub stride: usize,
    pub padding: usize,
    pub groups: usize,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("spatial projection: {message}"))
}

pub(crate) fn parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))
}

pub(crate) fn shaped_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
    dims: &[usize],
) -> Result<Parameter> {
    let p = parameter(tensors, name)?;
    if p.binding().logical_shape != dims {
        return Err(invalid(format!(
            "{name:?} has shape {:?}, expected {dims:?}; restore the matching model weights",
            p.binding().logical_shape
        )));
    }
    Ok(p)
}

impl SpatialProjection {
    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        tensors: &BTreeMap<String, TensorBinding>,
        x: &Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        self.forward_typed(op, tensors, x, channels, DataType::Float32)
    }

    pub(super) fn forward_typed(
        &self,
        op: &mut OpBuilder<'_>,
        tensors: &BTreeMap<String, TensorBinding>,
        x: &Value,
        channels: usize,
        dtype: DataType,
    ) -> Result<(Value, usize)> {
        let weight = parameter(tensors, &self.weight)?;
        let [out, inp, h, w] = *weight.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{:?} requires original rank-four convolution storage",
                self.weight
            )));
        };
        let groups = self.groups;
        if groups == 0
            || !channels.is_multiple_of(groups)
            || !out.is_multiple_of(groups)
            || out == 0
            || channels / groups != inp
            || h == 0
            || w == 0
        {
            return Err(invalid(format!(
                "{:?} cannot map {channels} channels with {groups} groups; restore the original convolution geometry",
                self.weight
            )));
        }
        let stride = i64::try_from(self.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("convolution stride must be positive and fit ONNX Int64"))?;
        let pad = i64::try_from(self.padding)
            .map_err(|_| invalid("convolution padding exceeds ONNX Int64"))?;
        let group =
            i64::try_from(groups).map_err(|_| invalid("convolution groups exceed ONNX Int64"))?;
        let weight = read_parameter(op, &weight, dtype)?;
        let bias = read_parameter(op, &shaped_parameter(tensors, &self.bias, &[out])?, dtype)?;
        let y = op.onnx(
            "Conv",
            &[x.into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("pads", Attribute::Ints(vec![pad; 4])),
                ("group", Attribute::Int(group)),
            ],
        )?;
        Ok((y, out))
    }
}

/// Downsample raster-order feature rows with convolutions before an affine readout.
pub struct RasterConvProjector {
    pub grid: [usize; 2],
    pub channels: usize,
    pub dtype: DataType,
    pub stages: Vec<SpatialProjection>,
    pub tensors: BTreeMap<String, TensorBinding>,
    pub projection: Linear,
}

impl RasterConvProjector {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        use super::patch_token_encoder::dim;

        let [height, width] = self.grid;
        let rows = height
            .checked_mul(width)
            .ok_or_else(|| invalid("raster row count overflows"))?;
        dim(rows)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let rows = graph.input(
            "image_features",
            self.dtype,
            vec![batch, rows.into(), self.channels.into()],
        )?;
        let projected = self.forward(&mut graph.ops(), rows)?;
        graph.output("projected_features", &projected)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, rows: Value) -> Result<Value> {
        use super::patch_token_encoder::dim;

        let [h, w, c] = [dim(self.grid[0])?, dim(self.grid[1])?, dim(self.channels)?];
        let raster = op.reshape_to(&rows, &[0, h, w, c])?;
        let mut x = op.transpose(&raster, &[0, 3, 1, 2])?;
        let mut width = self.channels;
        for stage in &self.stages {
            (x, width) = stage.forward_typed(op, &self.tensors, &x, width, self.dtype)?;
        }
        if width != self.projection.input_width() {
            return Err(invalid(format!(
                "downsamplers yield {width} channels but the readout needs {}; restore matching convolution and projection weights",
                self.projection.input_width()
            )));
        }
        let x = op.transpose(&x, &[0, 2, 3, 1])?;
        let x = op.reshape_to(&x, &[0, -1, dim(width)?])?;
        self.projection.forward(op, x)
    }
}
