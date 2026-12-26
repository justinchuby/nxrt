//! Macaron Conformer encoder with source-precision residual branches.
use super::{
    clipped_swiglu::ClippedSwiGlu,
    conformer_attention::{ConformerAttention, narrow_rms},
    conformer_convolution::{ConformerConvolution, ConformerConvolutionInputs},
    mel_subsample::DepthwiseMelSubsample,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::Linear,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct ConformerLayer {
    pub first_ffn: (Parameter, ClippedSwiGlu),
    pub attention: (Parameter, ConformerAttention),
    pub convolution: (Parameter, ConformerConvolution),
    pub last_ffn: (Parameter, ClippedSwiGlu),
}

/// Execute dense bidirectional encoding of unpadded or right-padded mel rows.
pub fn build_conformer_encoder(
    stem: &DepthwiseMelSubsample,
    layers: &[ConformerLayer],
    final_norm: &Parameter,
    epsilon: f32,
    ffn_scale: f32,
    bridge: Option<&Linear>,
    limits: Limits,
) -> Result<Graph> {
    let hidden = stem.projection.output_width();
    let dtype = stem.dtype;
    if layers.is_empty()
        || !epsilon.is_finite()
        || epsilon <= 0.
        || !ffn_scale.is_finite()
        || final_norm.binding().logical_shape != [hidden]
        || layers.iter().any(|l| {
            !l.first_ffn.1.accepts(hidden, dtype)
                || !l.last_ffn.1.accepts(hidden, dtype)
                || l.attention.1.dtype != dtype
                || l.convolution.1.dtype != dtype
                || [
                    &l.first_ffn.0,
                    &l.attention.0,
                    &l.convolution.0,
                    &l.last_ffn.0,
                ]
                .iter()
                .any(|p| p.binding().logical_shape != [hidden])
        })
    {
        return Err(MobiusError::InvalidArgument(
            "Conformer encoder needs nonempty matching layers, hidden-width norm scales, positive RMS epsilon, and finite FFN residual scale".into(),
        ));
    }
    if bridge.is_some_and(|p| p.input_width() != hidden) {
        return Err(MobiusError::InvalidArgument(format!(
            "Conformer decoder bridge must accept the encoder hidden width {hidden}; bind the original encoder-to-decoder projection"
        )));
    }
    let mut graph = GraphBuilder::new(limits);
    let (mel, mask) = stem.inputs(&mut graph)?;
    let op = &mut graph.ops();
    let (mut x, mask) = stem.forward(op, mel, mask)?;
    let scale = op.onnx(
        "Cast",
        &[Input::F32(ffn_scale)],
        &[("to", Attribute::Int(dtype.to_onnx().into()))],
    )?;
    let ffn = |op: &mut OpBuilder<'_>, x: Value, (p, f): &(Parameter, ClippedSwiGlu)| {
        let y = narrow_rms(op, &x, p, dtype, epsilon)?;
        let y = f.forward(op, y)?;
        let y = op.mul(&y, &scale)?;
        op.add(&x, &y)
    };
    for (i, l) in layers.iter().enumerate() {
        x = op.with_scope(format!("layers/{i}"), |op| {
            let x = ffn(op, x, &l.first_ffn)?;
            let y = narrow_rms(op, &x, &l.attention.0, dtype, epsilon)?;
            let y = l.attention.1.forward(op, y, &mask)?;
            let x = op.add(&x, &y)?;
            let y = narrow_rms(op, &x, &l.convolution.0, dtype, epsilon)?;
            let y = l.convolution.1.forward(
                op,
                ConformerConvolutionInputs {
                    hidden: y,
                    mask: mask.clone(),
                },
            )?;
            let x = op.add(&x, &y)?;
            ffn(op, x, &l.last_ffn)
        })?;
    }
    let x = narrow_rms(op, &x, final_norm, dtype, epsilon)?;
    let mask = op.cast(&mask, DataType::Int32)?;
    let memory = bridge
        .map(|bridge| {
            let wide = op.cast(&x, DataType::Float32)?;
            let memory = bridge.forward(op, wide)?;
            op.cast(&memory, dtype)
        })
        .transpose()?;
    graph.output("hidden_states", &x)?;
    graph.output("output_attention_mask", &mask)?;
    if let Some(memory) = memory {
        graph.output("encoder_memory", &memory)?;
    }
    graph.finish()
}
