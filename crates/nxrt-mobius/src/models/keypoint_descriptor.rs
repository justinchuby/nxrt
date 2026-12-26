//! Dense score and descriptor maps from a convolutional image pyramid.

use super::spatial_conv::SpatialProjection;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
    component::TensorBinding,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

mod sparse;
pub use sparse::SparseImageDescriptors;
pub struct DenseImageDescriptors {
    pub stages: Vec<[SpatialProjection; 2]>,
    pub scores: [SpatialProjection; 2],
    pub descriptors: [SpatialProjection; 2],
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl DenseImageDescriptors {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let height = graph.symbol("height")?;
        let width = graph.symbol("width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, 3.into(), height, width],
        )?;
        let (scores, descriptors) = self.forward(&mut graph.ops(), &pixels)?;
        graph.output("score_map", &scores)?;
        graph.output("descriptor_map", &descriptors)?;
        graph.finish()
    }

    fn pair(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        layers: &[SpatialProjection; 2],
    ) -> Result<(Value, usize)> {
        let (x, channels) = layers[0].forward(op, &self.tensors, x, channels)?;
        let x = op.unary("Relu", &x)?;
        layers[1].forward(op, &self.tensors, &x, channels)
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<(Value, Value)> {
        let cell = self.cell()?;
        let gray = op.onnx(
            "Gather",
            &[pixels.into(), Input::Ints(&[0])],
            &[("axis", Attribute::Int(1))],
        )?;
        let (mut x, mut channels) = (gray, 1);
        for (i, stage) in self.stages.iter().enumerate() {
            (x, channels) = self.pair(op, &x, channels, stage)?;
            x = op.unary("Relu", &x)?;
            if i + 1 != self.stages.len() {
                x = op.onnx(
                    "MaxPool",
                    &[(&x).into()],
                    &[
                        ("kernel_shape", Attribute::Ints(vec![2; 2])),
                        ("strides", Attribute::Ints(vec![2; 2])),
                    ],
                )?;
            }
        }
        let (logits, classes) = self.pair(op, &x, channels, &self.scores)?;
        if cell.checked_mul(cell).and_then(|n| n.checked_add(1)) != Some(classes) {
            return Err(invalid(
                "score logits must contain cell² offsets plus one dustbin",
            ));
        }
        let score = op.onnx(
            "Softmax",
            &[(&logits).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let offsets =
            i64::try_from(classes - 1).map_err(|_| invalid("score channels must fit Int64"))?;
        let score = op.onnx(
            "Slice",
            &[
                (&score).into(),
                Input::Ints(&[0]),
                Input::Ints(&[offsets]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let score = op.onnx(
            "DepthToSpace",
            &[(&score).into()],
            &[
                ("blocksize", Attribute::Int(cell as i64)),
                ("mode", Attribute::String(b"DCR".to_vec())),
            ],
        )?;
        let (descriptor, _) = self.pair(op, &x, channels, &self.descriptors)?;
        Ok((score, normalize(op, &descriptor)?))
    }

    fn cell(&self) -> Result<usize> {
        self.stages
            .len()
            .checked_sub(1)
            .and_then(|downs| u32::try_from(downs).ok())
            .and_then(|downs| 1usize.checked_shl(downs))
            .filter(|&cell| cell > 1)
            .ok_or_else(|| {
                invalid("need at least one downsampling stage and representable cell geometry")
            })
    }
}

fn normalize(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let length = op.onnx("ReduceL2", &[x.into(), Input::Ints(&[1])], &[])?;
    let length = op.onnx("Max", &[(&length).into(), Input::F32(1e-12)], &[])?;
    op.div(x, &length)
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("dense image descriptors: {message}"))
}
