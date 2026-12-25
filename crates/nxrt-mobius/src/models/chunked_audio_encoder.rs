//! Stack the four stages of an offline chunk-relative audio encoder.
use super::{
    audio_feed_forward::AudioFeedForward, causal_glu_conv::CausalGluConv,
    chunked_audio_attention::ChunkedAudioAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits},
    nn::RmsNorm,
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct ChunkedAudioBlock {
    pub before_attention: AudioFeedForward,
    pub attention: ChunkedAudioAttention,
    pub convolution: CausalGluConv,
    pub after_convolution: AudioFeedForward,
    pub output_norm: RmsNorm,
}

pub fn build(
    blocks: &[ChunkedAudioBlock],
    hidden: NonZeroUsize,
    dtype: DataType,
    limits: Limits,
) -> Result<Graph> {
    if blocks.is_empty() {
        return Err(MobiusError::InvalidArgument(
            "chunked audio encoder needs at least one source block".into(),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let frames = graph.symbol("frames")?;
    let mut x = graph.input(
        "audio_embeddings",
        dtype,
        vec![batch, frames, hidden.get().into()],
    )?;
    let mask = graph.input("audio_attention_mask", DataType::Bool, vec![batch, frames])?;
    let op = &mut graph.ops();
    for (i, block) in blocks.iter().enumerate() {
        x = op.with_scope(format!("audio_encoder/layers/{i}"), |op| {
            let x = block.before_attention.forward(op, x)?;
            let x = block.attention.forward(op, x, &mask)?;
            let x = block.convolution.forward(op, x)?;
            let x = block.after_convolution.forward(op, x)?;
            block
                .after_convolution
                .finish_block(op, &x, &block.output_norm)
        })?;
    }
    graph.output("audio_hidden_states", &x)?;
    graph.finish()
}
