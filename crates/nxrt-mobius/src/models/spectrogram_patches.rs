//! Pre-normalized Transformer over frequency-major spectrogram patches.
use super::feature_transformer::FeatureTransformer;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    component::ComponentArtifact,
    functional::{self, ConvGeometry},
    nn::{self, LayerNorm, Linear},
};
use nxrt_ir::{Attribute, DataType};

pub struct SpectrogramPatches {
    pub frames: usize,
    pub bins: usize,
    pub strides: [i64; 2],
    pub projection: Parameter,
    pub bias: Parameter,
    pub prefixes: [Parameter; 2],
    pub positions: Parameter,
    pub encoder: FeatureTransformer,
}

pub struct PooledClassification {
    pub norm: LayerNorm,
    pub projection: Option<Linear>,
}

impl SpectrogramPatches {
    /// Input `[batch, frames, bins]`; optional one/zero key visibility
    /// `[batch, patches + 2]`, including both prefix tokens.
    pub fn build(
        &self,
        limits: Limits,
        masked: bool,
        classifier: Option<&PooledClassification>,
    ) -> Result<ComponentArtifact> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "spectrogram projection requires [hidden, 1, frequency, time] weights, positive strides, and an exact prefix-inclusive position table".into(),
        )
        };
        let &[hidden, 1, kernel_f, kernel_t] = self.projection.binding().logical_shape.as_slice()
        else {
            return Err(invalid());
        };
        let [stride_f, stride_t] = self.strides.map(usize::try_from);
        let (Ok(stride_f), Ok(stride_t)) = (stride_f, stride_t) else {
            return Err(invalid());
        };
        if [hidden, kernel_f, kernel_t, stride_f, stride_t].contains(&0) {
            return Err(invalid());
        }
        let patches_f = self.bins.checked_sub(kernel_f).ok_or_else(invalid)? / stride_f + 1;
        let patches_t = self.frames.checked_sub(kernel_t).ok_or_else(invalid)? / stride_t + 1;
        let patches = patches_f.checked_mul(patches_t).ok_or_else(invalid)?;
        let positions = patches.checked_add(2).ok_or_else(invalid)?;
        if self.positions.binding().logical_shape != [1, positions, hidden]
            || self.bias.binding().logical_shape != [hidden]
            || self
                .prefixes
                .iter()
                .any(|p| p.binding().logical_shape != [1, 1, hidden])
        {
            return Err(invalid());
        }
        let hidden = i64::try_from(hidden).map_err(|_| invalid())?;
        let patches = i64::try_from(patches).map_err(|_| invalid())?;
        let dtype = self.encoder.dtype;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let x = graph.input(
            "input_values",
            dtype,
            vec![batch, self.frames.into(), self.bins.into()],
        )?;
        let mask = masked
            .then(|| {
                graph.input(
                    "attention_mask",
                    DataType::Int64,
                    vec![batch, positions.into()],
                )
            })
            .transpose()?;
        let mut op = graph.ops();
        let visibility = mask
            .map(|mask| {
                let keep = op.onnx("Equal", &[(&mask).into(), Input::I64(1)], &[])?;
                op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[1, 2])], &[])
            })
            .transpose()?;
        let x = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[1])], &[])?;
        let x = op.transpose(&x, &[0, 1, 3, 2])?;
        let weight = nn::read_parameter(&mut op, &self.projection, dtype)?;
        let bias = nn::read_parameter(&mut op, &self.bias, dtype)?;
        let x = functional::conv(
            &mut op,
            &x,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &self.strides,
                dilations: &[1, 1],
                pads_begin: &[0, 0],
                pads_end: &[0, 0],
                groups: 1,
            },
        )?;
        let x = op.reshape_to(&x, &[0, hidden, patches])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let batch = op.onnx("Shape", &[(&x).into()], &[("end", Attribute::Int(1))])?;
        let token_shape = op.onnx(
            "Concat",
            &[(&batch).into(), Input::Ints(&[1, hidden])],
            &[("axis", Attribute::Int(0))],
        )?;
        let mut expand = |parameter| {
            let token = nn::read_parameter(&mut op, parameter, dtype)?;
            op.onnx("Expand", &[(&token).into(), (&token_shape).into()], &[])
        };
        let first = expand(&self.prefixes[0])?;
        let second = expand(&self.prefixes[1])?;
        let x = op.onnx(
            "Concat",
            &[(&first).into(), (&second).into(), (&x).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let positions = nn::read_parameter(&mut op, &self.positions, dtype)?;
        let x = op.add(&x, &positions)?;
        let sequence = self.encoder.forward(&mut op, x, visibility.as_ref())?;
        let mut token = |i| {
            op.onnx(
                "Gather",
                &[(&sequence).into(), Input::I64(i)],
                &[("axis", Attribute::Int(1))],
            )
        };
        let first = token(0)?;
        let second = token(1)?;
        let sum = op.add(&first, &second)?;
        let half = op.onnx(
            "Cast",
            &[Input::F32(0.5)],
            &[("to", Attribute::Int(i64::from(dtype.to_onnx())))],
        )?;
        let pooled = op.mul(&sum, &half)?;
        if let Some(head) = classifier {
            let logits = head.norm.forward(&mut op, pooled)?;
            let logits = match &head.projection {
                Some(projection) => projection.forward(&mut op, logits)?,
                None => logits,
            };
            graph.output("logits", &logits)?;
        } else {
            graph.output("last_hidden_state", &sequence)?;
            graph.output("pooler_output", &pooled)?;
        }
        graph.finish_component()
    }
}
