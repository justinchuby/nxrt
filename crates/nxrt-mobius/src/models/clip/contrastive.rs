use super::{bad, pooled::PooledVisionTower};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    component::LinearWeights,
    models::absolute_seq2seq::{AbsoluteSequence, EncoderStack, TokenPool},
    nn::read_parameter,
};
use nxrt_ir::{DataType, Graph};

/// Compose independent text and image batches, exposing dense retrieval outputs.
pub fn build(
    text: &AbsoluteSequence,
    encoder: &EncoderStack,
    pool: TokenPool,
    text_projection: &LinearWeights,
    vision: &PooledVisionTower,
    logit_scale: &Parameter,
    limits: Limits,
) -> Result<Graph> {
    let binding = logit_scale.binding();
    if binding.storage_dtype != DataType::Float32
        || !binding.storage_shape.is_empty()
        || !binding.logical_shape.is_empty()
        || binding.packed_format.is_some()
    {
        return Err(bad(
            "contrastive scaling",
            "requires the original unpacked Float32 logit-scale scalar",
        ));
    }
    let projection = text.linear(text_projection)?;
    let text_width = projection.output_width();
    let image_width = vision.projection_width();
    if image_width != Some(text_width) {
        return Err(bad(
            "contrastive projection",
            &format!(
                "text projection width is {text_width}, image projection width is {image_width:?}; supply both projections with the same output width"
            ),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("paired_contrastive");
    let (_, text) = text.encode_pooled_text(&mut graph, encoder, pool, Some(&projection))?;
    let image = vision.encode_images(&mut graph)?.pooled;
    let mut op = graph.ops();
    let text = normalize(&mut op, &text)?;
    let image = normalize(&mut op, &image)?;
    let scale = read_parameter(&mut op, logit_scale, DataType::Float32)?;
    let scale = op.unary("Exp", &scale)?;
    let columns = op.transpose(&image, &[1, 0])?;
    let scores = op.matmul(&text, &columns)?;
    let per_text = op.mul(&scores, &scale)?;
    let per_image = op.transpose(&per_text, &[1, 0])?;
    graph.output("logits_per_image", &per_image)?;
    graph.output("logits_per_text", &per_text)?;
    graph.output("text_embeds", &text)?;
    graph.output("image_embeds", &image)?;
    graph.finish()
}

fn normalize(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let squares = op.mul(x, x)?;
    let sum = op.onnx("ReduceSum", &[(&squares).into(), Input::Ints(&[-1])], &[])?;
    let denom = op.unary("Sqrt", &sum)?;
    op.div(x, &denom)
}
