//! Frame normalization, learned compression, and two causal downsampling stages.

use super::absolute_seq2seq::{dimension, unsqueeze};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

const FLOAT: DataType = DataType::Float32;

pub struct CausalWaveformStage {
    pub weight: Parameter,
    pub bias: Parameter,
}

impl CausalWaveformStage {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, mask: &Value) -> Result<(Value, Value)> {
        let weight = read_parameter(op, &self.weight, FLOAT)?;
        let bias = read_parameter(op, &self.bias, FLOAT)?;
        let attrs = [
            ("strides", Attribute::Ints(vec![2])),
            ("pads", Attribute::Ints(vec![4, 0])),
        ];
        let y = op.onnx(
            "Conv",
            &[x.into(), (&weight).into(), (&bias).into()],
            &attrs,
        )?;
        let ones = op.constant(&TensorData::from_raw(
            FLOAT,
            vec![1, 1, 5],
            1f32.to_le_bytes().repeat(5),
        ))?;
        let mask = op.onnx("Conv", &[mask.into(), (&ones).into()], &attrs)?;
        let mask = op.onnx("Greater", &[(&mask).into(), Input::F32(0.)], &[])?;
        let mask = op.cast(&mask, FLOAT)?;
        Ok((op.mul(&y, &mask)?, mask))
    }
}

pub struct CausalWaveformEmbedder {
    pub projection: Linear,
    pub log_scale: Parameter,
    pub stages: [CausalWaveformStage; 2],
}

impl CausalWaveformEmbedder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (x, mask) = self.forward(&mut graph, "attention_mask")?;
        graph.output("audio_embeddings", &x)?;
        graph.output("audio_attention_mask", &mask)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        graph: &mut GraphBuilder,
        mask_name: &str,
    ) -> Result<(Value, Value)> {
        let frame = i64::try_from(self.projection.input_width()).map_err(|_| {
            MobiusError::InvalidArgument("waveform frame size exceeds ONNX Int64".into())
        })?;
        let hidden = self.projection.output_width();
        let Some(wide) = hidden.checked_mul(2) else {
            return Err(MobiusError::InvalidArgument(
                "waveform convolution width overflows".into(),
            ));
        };
        if self.stages[0].weight.binding().logical_shape != [wide, hidden, 5]
            || self.stages[1].weight.binding().logical_shape != [hidden, wide, 5]
            || self.stages[0].bias.binding().logical_shape != [wide]
            || self.stages[1].bias.binding().logical_shape != [hidden]
            || !self.log_scale.binding().logical_shape.is_empty()
        {
            return Err(MobiusError::InvalidArgument(
                "waveform embedder needs a scalar log scale and matching five-tap causal convolutions".into(),
            ));
        }
        let batch = graph.symbol("batch")?;
        let samples = graph.symbol("samples")?;
        let values = graph.input("input_values", FLOAT, vec![batch, samples])?;
        let mask = graph.input(mask_name, DataType::Int64, vec![batch, samples])?;
        let mut op = graph.ops();
        let frames = op.reshape_to(&values, &[0, -1, frame])?;
        let mean = |op: &mut OpBuilder<'_>, x: &Value| {
            op.onnx("ReduceMean", &[x.into(), Input::Ints(&[-1])], &[])
        };
        let m = mean(&mut op, &frames)?;
        let centered = op.sub(&frames, &m)?;
        let squared = op.mul(&centered, &centered)?;
        let variance = mean(&mut op, &squared)?;
        let v = op.onnx("Add", &[(&variance).into(), Input::F32(1e-6)], &[])?;
        let std = op.unary("Sqrt", &v)?;
        let x = op.onnx("Div", &[(&centered).into(), (&std).into()], &[])?;
        let scale = read_parameter(&mut op, &self.log_scale, FLOAT)?;
        let scale = op.unary("Exp", &scale)?;
        let x = op.mul(&x, &scale)?;
        let x = op.unary("Asinh", &x)?;
        let x = self.projection.forward(&mut op, x)?;
        let x = Activation::Silu.forward(&mut op, x)?;
        let frame_shape = op.shape(&frames)?;
        let sample_mask = op.reshape(&mask, &frame_shape)?;
        let valid = op.onnx(
            "ReduceSum",
            &[(&sample_mask).into(), Input::Ints(&[1, 2])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let valid = op.onnx("Div", &[(&valid).into(), Input::I64(frame)], &[])?;
        let valid = unsqueeze(&mut op, &valid, &[1])?;
        let count = dimension(&mut op, &x, 1)?;
        let axis = op.onnx(
            "Range",
            &[Input::I64(0), (&count).into(), Input::I64(1)],
            &[],
        )?;
        let mask = op.onnx("Less", &[(&axis).into(), (&valid).into()], &[])?;
        let mask = unsqueeze(&mut op, &mask, &[1])?;
        let mask = op.cast(&mask, FLOAT)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.mul(&x, &mask)?;
        let (x, mask) = self.stages[0].forward(&mut op, &x, &mask)?;
        let x = Activation::Silu.forward(&mut op, x)?;
        let (x, mask) = self.stages[1].forward(&mut op, &x, &mask)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let mask = op.onnx("Squeeze", &[(&mask).into(), Input::Ints(&[1])], &[])?;
        let mask = op.cast(&mask, DataType::Bool)?;
        Ok((x, mask))
    }
}
