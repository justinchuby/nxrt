use super::{
    bad, packed_patches::PackedPatchTower, pooled::PooledVisionTower, probe::ProbeVisionTower,
};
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
    validate_term(logit_scale, &[])?;
    let projection = text.linear(text_projection)?;
    validate_widths(projection.output_width(), vision.projection_width())?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("paired_contrastive");
    let (_, text) = text.encode_pooled_text(&mut graph, encoder, pool, Some(&projection))?;
    let image = vision.encode_images(&mut graph)?.pooled;
    write_scores(&mut graph, &text, &image, logit_scale, None)?;
    graph.finish()
}

/// Input layout of a vision tower with a learned probe readout.
pub enum BiasedVisionTower<'a> {
    FixedGrid(&'a ProbeVisionTower),
    PackedPatches(&'a PackedPatchTower),
}

impl BiasedVisionTower<'_> {
    fn pooler_width(&self) -> Option<usize> {
        match self {
            Self::FixedGrid(tower) => tower.pooler_width(),
            Self::PackedPatches(tower) => tower.pooler_width(),
        }
    }

    fn encode_images(&self, graph: &mut GraphBuilder) -> Result<Option<Value>> {
        let (_, pooled) = match self {
            Self::FixedGrid(tower) => tower.encode_images(graph)?,
            Self::PackedPatches(tower) => tower.encode_images(graph)?,
        };
        Ok(pooled)
    }
}

/// Compose last-token text pooling with learned-probe image pooling and
/// expose scaled and biased cosine logits, without a probability transform.
pub fn build_biased(
    text: &AbsoluteSequence,
    encoder: &EncoderStack,
    text_projection: &LinearWeights,
    vision: BiasedVisionTower<'_>,
    logit_scale: &Parameter,
    logit_bias: &Parameter,
    limits: Limits,
) -> Result<Graph> {
    validate_term(logit_scale, &[1])?;
    validate_term(logit_bias, &[1])?;
    let projection = text.linear(text_projection)?;
    validate_widths(projection.output_width(), vision.pooler_width())?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("paired_biased_contrastive");
    let (_, text) = text.encode_last_token_text(&mut graph, encoder, &projection)?;
    let image = vision.encode_images(&mut graph)?.ok_or_else(|| {
        bad(
            "contrastive image readout",
            "requires the original learned vision pooler",
        )
    })?;
    write_scores(&mut graph, &text, &image, logit_scale, Some(logit_bias))?;
    graph.finish()
}

fn validate_term(parameter: &Parameter, shape: &[usize]) -> Result<()> {
    let binding = parameter.binding();
    if binding.storage_dtype != DataType::Float32
        || binding.storage_shape != shape
        || binding.logical_shape != shape
        || binding.packed_format.is_some()
    {
        return Err(bad(
            "contrastive scoring",
            &format!(
                "requires the original unpacked Float32 parameter {:?} with shape {shape:?}; got {:?} {:?}",
                binding.name, binding.storage_dtype, binding.storage_shape
            ),
        ));
    }
    Ok(())
}

fn validate_widths(text_width: usize, image_width: Option<usize>) -> Result<()> {
    if image_width != Some(text_width) {
        return Err(bad(
            "contrastive projection",
            &format!(
                "text projection width is {text_width}, image pooler width is {image_width:?}; supply both readouts with the same output width"
            ),
        ));
    }
    Ok(())
}

fn write_scores(
    graph: &mut GraphBuilder,
    text: &Value,
    image: &Value,
    logit_scale: &Parameter,
    logit_bias: Option<&Parameter>,
) -> Result<()> {
    let mut op = graph.ops();
    let text = normalize(&mut op, text)?;
    let image = normalize(&mut op, image)?;
    let scale = read_parameter(&mut op, logit_scale, DataType::Float32)?;
    let scale = op.unary("Exp", &scale)?;
    let columns = op.transpose(&image, &[1, 0])?;
    let scores = op.matmul(&text, &columns)?;
    let per_text = op.mul(&scores, &scale)?;
    let per_text = if let Some(bias) = logit_bias {
        let bias = read_parameter(&mut op, bias, DataType::Float32)?;
        op.add(&per_text, &bias)?
    } else {
        per_text
    };
    let per_image = op.transpose(&per_text, &[1, 0])?;
    graph.output("logits_per_image", &per_image)?;
    graph.output("logits_per_text", &per_text)?;
    graph.output("text_embeds", &text)?;
    graph.output("image_embeds", &image)
}

fn normalize(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let squares = op.mul(x, x)?;
    let sum = op.onnx("ReduceSum", &[(&squares).into(), Input::Ints(&[-1])], &[])?;
    let denom = op.unary("Sqrt", &sum)?;
    op.div(x, &denom)
}
