//! Macaron Conformer encoder with source-precision residual branches.
use super::{
    clipped_swiglu::ClippedSwiGlu,
    conformer_attention::{ConformerAttention, narrow_rms},
    conformer_convolution::{ConformerConvolution, ConformerConvolutionInputs},
    frame_boundary::FrameBoundary,
    mel_subsample::DepthwiseMelSubsample,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::Linear,
};
use nxrt_ir::{DataType, Graph};

pub struct ConformerLayer {
    pub first_ffn: (Parameter, ClippedSwiGlu),
    pub attention: (Parameter, ConformerAttention),
    pub convolution: (Parameter, ConformerConvolution),
    pub last_ffn: (Parameter, ClippedSwiGlu),
}

pub enum ConformerReadout<'a> {
    None,
    DecoderMemory(&'a Linear),
    LayerLogits {
        memory: Option<(
            &'a Linear,
            &'a [super::normalized_cross_attention::NormalizedCrossAttention],
        )>,
        index: usize,
        projection: &'a Linear,
        boundary: Option<(usize, &'a FrameBoundary)>,
    },
}

/// Execute dense bidirectional encoding of unpadded or right-padded mel rows.
pub fn build_conformer_encoder(
    stem: &DepthwiseMelSubsample,
    layers: &[ConformerLayer],
    final_norm: &Parameter,
    epsilon: f32,
    ffn_scale: f32,
    readout: ConformerReadout<'_>,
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
    match readout {
        ConformerReadout::DecoderMemory(p)
        | ConformerReadout::LayerLogits { projection: p, .. }
            if p.input_width() != hidden =>
        {
            return Err(MobiusError::InvalidArgument(format!(
                "Conformer readout must accept encoder width {hidden}; bind the matching projection"
            )));
        }
        ConformerReadout::LayerLogits { index, .. } if index >= layers.len() => {
            return Err(MobiusError::InvalidArgument(format!(
                "Conformer readout layer {index} is outside depth {}; select an existing layer",
                layers.len()
            )));
        }
        ConformerReadout::LayerLogits {
            boundary: Some((index, head)),
            ..
        } if index >= layers.len()
            || head.encoder_projection.input_width() != hidden
            || head.input_dtype != dtype =>
        {
            return Err(MobiusError::InvalidArgument(format!(
                "Conformer boundary readout needs a layer within depth {}, encoder width {hidden}, and {dtype:?} input; got layer {index}",
                layers.len()
            )));
        }
        _ => {}
    }
    let mut graph = GraphBuilder::new(limits);
    let (mel, mel_mask) = stem.inputs(&mut graph)?;
    let op = &mut graph.ops();
    let (mut x, mask) = stem.forward(op, mel.clone(), mel_mask.clone())?;
    let scale = op.float_scalar(ffn_scale, dtype)?;
    let ffn = |op: &mut OpBuilder<'_>, x: Value, (p, f): &(Parameter, ClippedSwiGlu)| {
        let y = narrow_rms(op, &x, p, dtype, epsilon)?;
        let y = f.forward(op, y)?;
        let y = op.mul(&y, &scale)?;
        op.add(&x, &y)
    };
    let mut logits = None;
    let mut boundary_logits = None;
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
        if let ConformerReadout::LayerLogits {
            index,
            projection,
            boundary,
            ..
        } = readout
        {
            if i == index {
                let wide = op.shared_f32(&x)?;
                logits = Some(projection.forward(op, wide)?);
            }
            if let Some((layer, head)) = boundary
                && i == layer
            {
                boundary_logits = Some(head.forward(op, &x, &mel, &mel_mask, stem.mel_bins)?);
            }
        }
    }
    let x = narrow_rms(op, &x, final_norm, dtype, epsilon)?;
    let mask = op.cast(&mask, DataType::Int32)?;
    let bridge = match readout {
        ConformerReadout::DecoderMemory(bridge) => Some(bridge),
        ConformerReadout::LayerLogits {
            memory: Some((bridge, _)),
            ..
        } => Some(bridge),
        _ => None,
    };
    let memory = if let Some(bridge) = bridge {
        let wide = op.shared_f32(&x)?;
        let memory = bridge.forward(op, wide)?;
        Some(op.cast(&memory, dtype)?)
    } else {
        None
    };
    graph.output("hidden_states", &x)?;
    graph.output("output_attention_mask", &mask)?;
    if let (
        Some(memory),
        ConformerReadout::LayerLogits {
            memory: Some((_, layers)),
            ..
        },
    ) = (&memory, &readout)
    {
        for (i, layer) in layers.iter().enumerate() {
            layer.validate()?;

            let op = &mut graph.ops();
            let bank = layer.project_memory(op, memory)?;
            let [k, v] = bank.operands();
            graph.output(&format!("key.{i}"), k)?;
            graph.output(&format!("value.{i}"), v)?;
        }
    } else if let Some(memory) = memory {
        graph.output("encoder_memory", &memory)?;
    }
    if let Some(logits) = logits {
        graph.output("word_timestamp_logits", &logits)?;
    }
    if let Some(logits) = boundary_logits {
        graph.output("word_boundary_logits", &logits)?;
    }
    graph.finish()
}
