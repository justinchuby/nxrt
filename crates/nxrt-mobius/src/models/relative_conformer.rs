//! Float32 Macaron encoder with relative attention and a final norm per block.
use super::{
    conformer_convolution::{ConformerConvolution, ConformerConvolutionInputs},
    mel_subsample::DepthwiseMelSubsample,
    relative_frame_attention::RelativeFrameAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Mlp},
};
use nxrt_ir::{DataType, Graph};

pub struct RelativeConformerBlock {
    pub first_ffn: (LayerNorm, Mlp),
    pub attention: (LayerNorm, RelativeFrameAttention),
    pub convolution: (LayerNorm, ConformerConvolution),
    pub last_ffn: (LayerNorm, Mlp),
    pub output_norm: LayerNorm,
}

/// Run the mel stem and Conformer stack with the source's query/key visibility.
pub fn build_relative_conformer(
    stem: &DepthwiseMelSubsample,
    layers: &[RelativeConformerBlock],
    input_scale: f32,
    limits: Limits,
) -> Result<Graph> {
    if layers.is_empty()
        || stem.dtype != DataType::Float32
        || !input_scale.is_finite()
        || input_scale <= 0.
    {
        return Err(MobiusError::InvalidArgument(
            "relative Conformer requires a Float32 mel stem, nonempty layers and positive finite input scale".into(),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    let (features, mask) = stem.inputs(&mut graph)?;
    let op = &mut graph.ops();
    let (mut x, mask) = stem.forward(op, features, mask)?;
    if input_scale != 1. {
        x = op.onnx("Mul", &[(&x).into(), Input::F32(input_scale)], &[])?;
    }
    let query = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1, 3])], &[])?;
    let key = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1, 2])], &[])?;
    let keep = op.onnx("And", &[(&query).into(), (&key).into()], &[])?;
    let ffn = |op: &mut OpBuilder<'_>, x: Value, (norm, ffn): &(LayerNorm, Mlp)| {
        let y = norm.forward(op, x.clone())?;
        let y = ffn.forward(op, y)?;
        let y = op.onnx("Mul", &[(&y).into(), Input::F32(0.5)], &[])?;
        op.add(&x, &y)
    };
    for (i, l) in layers.iter().enumerate() {
        x = op.with_scope(format!("layers/{i}"), |op| {
            let x = ffn(op, x, &l.first_ffn)?;
            let y = l.attention.0.forward(op, x.clone())?;
            let y = l.attention.1.forward_visible(op, y, &keep)?;
            let x = op.add(&x, &y)?;
            let y = l.convolution.0.forward(op, x.clone())?;
            let y = l.convolution.1.forward(
                op,
                ConformerConvolutionInputs {
                    hidden: y,
                    mask: mask.clone(),
                },
            )?;
            let x = op.add(&x, &y)?;
            let x = ffn(op, x, &l.last_ffn)?;
            l.output_norm.forward(op, x)
        })?;
    }
    let mask = op.cast(&mask, DataType::Int32)?;
    graph.output("last_hidden_state", &x)?;
    graph.output("output_attention_mask", &mask)?;
    graph.finish()
}
