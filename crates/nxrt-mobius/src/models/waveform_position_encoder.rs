//! Valid waveform subsampling and grouped positional convolution.
use super::{
    clip::NormWeights,
    patch_token_encoder::{Block, Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    functional::{ConvGeometry, conv},
    nn::{Activation, Linear},
};
use nxrt_ir::{DataType, Graph};
use std::{collections::BTreeMap, num::NonZeroUsize};

pub struct TemporalConv {
    pub weight: String,
    pub bias: Option<String>,
    pub kernel: NonZeroUsize,
    pub stride: NonZeroUsize,
    pub groups: NonZeroUsize,
}

pub struct FeatureStage {
    pub convolution: TemporalConv,
    pub norm: NormWeights,
}

pub struct WaveformPositionEncoder {
    pub stages: Vec<FeatureStage>,
    pub projection_norm: NormWeights,
    pub projection: LinearWeights,
    pub position: TemporalConv,
    pub blocks: Vec<Block>,
    pub final_norm: NormWeights,
    pub activation: Activation,
    pub epsilon: f32,
    pub heads: NonZeroUsize,
    pub hidden: NonZeroUsize,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl TemporalConv {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        weights: &Weights<'_>,
        input: &Value,
        padding: [i64; 2],
    ) -> Result<Value> {
        let weight = weights.read(op, &self.weight)?;
        let bias = self
            .bias
            .as_ref()
            .map(|name| weights.read(op, name))
            .transpose()?;
        conv(
            op,
            input,
            &weight,
            bias.as_ref(),
            ConvGeometry {
                strides: &[dim(self.stride.get())?],
                dilations: &[1],
                pads_begin: &padding[..1],
                pads_end: &padding[1..],
                groups: dim(self.groups.get())?,
            },
        )
    }
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

impl WaveformPositionEncoder {
    fn reduced_mask(&self, op: &mut OpBuilder<'_>, mask: &Value, x: &Value) -> Result<Value> {
        let mut counts = op.onnx("ReduceSum", &[mask.into(), Input::Ints(&[-1])], &[])?;
        for stage in &self.stages {
            let stride = dim(stage.convolution.stride.get())?;
            let kernel = dim(stage.convolution.kernel.get())?;
            // Nonnegative lengths permit integer division to implement floor.
            let numerator = op.onnx("Add", &[(&counts).into(), (stride - kernel).into()], &[])?;
            let numerator = op.onnx("Max", &[(&numerator).into(), 0i64.into()], &[])?;
            counts = op.onnx("Div", &[(&numerator).into(), stride.into()], &[])?;
        }
        let shape = op.shape(x)?;
        let len = op.onnx("Gather", &[(&shape).into(), 1i64.into()], &[])?;
        let frames = op.onnx("Range", &[0i64.into(), (&len).into(), 1i64.into()], &[])?;
        op.onnx("Less", &[(&frames).into(), (&counts).into()], &[])
    }

    /// With a mask, each batch item must have a nonempty valid span after
    /// subsampling. Sample masks are binary and right padded.
    pub fn build(&self, masked: bool, limits: Limits) -> Result<Graph> {
        self.build_readout(masked, None, limits)
    }

    /// Replace the feature output with frame-wise vocabulary logits.
    pub fn build_ctc(&self, head: &Linear, masked: bool, limits: Limits) -> Result<Graph> {
        if head.input_width() != self.hidden.get() {
            return Err(invalid(format!(
                "waveform CTC head accepts {} lanes, but encoder emits {}; use the original head for this encoder",
                head.input_width(),
                self.hidden
            )));
        }
        self.build_readout(masked, Some(head), limits)
    }

    fn build_readout(&self, masked: bool, head: Option<&Linear>, limits: Limits) -> Result<Graph> {
        let hidden = dim(self.hidden.get())?;
        let heads = dim(self.heads.get())?;
        let kernel = dim(self.position.kernel.get())?;
        if self.stages.is_empty()
            || self.blocks.is_empty()
            || hidden % heads != 0
            || kernel % 2 != 0
            || self.position.stride.get() != 1
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "waveform encoder requires nonempty stages and blocks, heads dividing the hidden width, an even stride-one position kernel, and positive finite epsilon",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let samples = graph.symbol("samples")?;
        let mut x = graph.input(
            "input_values",
            DataType::Float32,
            vec![batch, 1.into(), samples],
        )?;
        let mask = masked
            .then(|| graph.input("padding_mask", DataType::Int64, vec![batch, samples]))
            .transpose()?;
        let weights = Weights {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let conv_norm = Weights {
            tensors: &self.tensors,
            epsilon: 1e-5,
        };
        let op = &mut graph.ops();
        for (i, stage) in self.stages.iter().enumerate() {
            x = op.with_scope(format!("subsampling/{i}"), |op| {
                let x = stage.convolution.forward(op, &weights, &x, [0, 0])?;
                let x = op.transpose(&x, &[0, 2, 1])?;
                let x = conv_norm.norm(op, &stage.norm, x)?;
                let x = self.activation.forward(op, x)?;
                if i + 1 == self.stages.len() {
                    Ok(x)
                } else {
                    op.transpose(&x, &[0, 2, 1])
                }
            })?;
        }
        x = weights.norm(op, &self.projection_norm, x)?;
        x = weights.linear(op, &self.projection, x)?;
        let visible = mask
            .as_ref()
            .map(|mask| self.reduced_mask(op, mask, &x))
            .transpose()?;
        let keys = if let Some(visible) = &visible {
            let valid = unsqueeze(op, visible, &[-1])?;
            x = op.onnx(
                "Where",
                &[(&valid).into(), (&x).into(), Input::F32(0.)],
                &[],
            )?;
            Some(unsqueeze(op, visible, &[1, 2])?)
        } else {
            None
        };
        let position = op.transpose(&x, &[0, 2, 1])?;
        // The source drops the last output of a symmetrically padded even kernel.
        let position =
            self.position
                .forward(op, &weights, &position, [kernel / 2, kernel / 2 - 1])?;
        let position = self.activation.forward(op, position)?;
        let position = op.transpose(&position, &[0, 2, 1])?;
        x = op.add(&x, &position)?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("encoder/{i}"), |op| {
                weights.block(op, block, x, heads, hidden, keys.as_ref())
            })?;
        }
        let out = weights.norm(op, &self.final_norm, x)?;
        let (name, out) = if let Some(head) = head {
            ("logits", head.forward(op, out)?)
        } else {
            ("last_hidden_state", out)
        };
        let mask = visible
            .as_ref()
            .map(|x| op.cast(x, DataType::Int32))
            .transpose()?;
        graph.output(name, &out)?;
        if let Some(mask) = mask {
            graph.output("attention_mask", &mask)?;
        }
        graph.finish()
    }
}
