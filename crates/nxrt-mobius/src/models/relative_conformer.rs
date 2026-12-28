//! Float32 Macaron encoder with relative attention and a final norm per block.
use super::{
    conformer_convolution::{AffineConv1d, ConformerConvolution, ConformerConvolutionInputs},
    mel_subsample::DepthwiseMelSubsample,
    relative_frame_attention::RelativeFrameAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    functional::{ConvGeometry, conv},
    nn::{LayerNorm, Mlp, read_parameter},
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
    build(stem, layers, input_scale, None, limits)
}

/// Run the encoder and its pointwise convolutional CTC readout.
pub fn build_relative_conformer_ctc(
    stem: &DepthwiseMelSubsample,
    layers: &[RelativeConformerBlock],
    input_scale: f32,
    head: &AffineConv1d,
    limits: Limits,
) -> Result<Graph> {
    let width = stem.projection.output_width();
    let [vocab, channels, 1] = *head.weight.binding().logical_shape.as_slice() else {
        return Err(MobiusError::InvalidArgument(
            "relative Conformer CTC weight must be [vocabulary, hidden, 1]".into(),
        ));
    };
    if vocab == 0
        || channels != width
        || head
            .bias
            .as_ref()
            .is_some_and(|bias| bias.binding().logical_shape != [vocab])
    {
        return Err(MobiusError::InvalidArgument(
            "relative Conformer CTC needs a nonempty vocabulary, encoder-width channels and matching bias".into(),
        ));
    }
    build(stem, layers, input_scale, Some(head), limits)
}

fn build(
    stem: &DepthwiseMelSubsample,
    layers: &[RelativeConformerBlock],
    input_scale: f32,
    head: Option<&AffineConv1d>,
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
    if let Some(head) = head {
        let weight = read_parameter(op, &head.weight, DataType::Float32)?;
        let bias = head
            .bias
            .as_ref()
            .map(|bias| read_parameter(op, bias, DataType::Float32))
            .transpose()?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let logits = conv(
            op,
            &x,
            &weight,
            bias.as_ref(),
            ConvGeometry {
                strides: &[1],
                dilations: &[1],
                pads_begin: &[0],
                pads_end: &[0],
                groups: 1,
            },
        )?;
        let logits = op.transpose(&logits, &[0, 2, 1])?;
        graph.output("logits", &logits)?;
    } else {
        graph.output("last_hidden_state", &x)?;
    }
    graph.output("output_attention_mask", &mask)?;
    graph.finish()
}
