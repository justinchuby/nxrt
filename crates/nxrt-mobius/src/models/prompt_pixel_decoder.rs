//! Fuse prompt-conditioned image memory with higher-resolution feature maps.

use super::{absolute_seq2seq::prompt_bias, spatial_prompt_encoder::PromptAttention};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Dim, Graph};
use std::num::NonZeroUsize;

const FLOAT: DataType = DataType::Float32;

pub struct PixelDecoderStage {
    pub conv: [Parameter; 2],
    pub norm: [Parameter; 2],
}

pub struct PromptPixelDecoder {
    pub width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub prompt_attention: PromptAttention,
    pub prompt_norm: LayerNorm,
    pub stages: Vec<PixelDecoderStage>,
    pub mask_embedder: [Linear; 3],
    pub instance: [Parameter; 2],
    pub semantic: [Parameter; 2],
}

impl PromptPixelDecoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let height = graph.symbol("height")?;
        let spatial_width = graph.symbol("width")?;
        let queries = graph.symbol("queries")?;
        let tokens = graph.symbol("prompt_rows")?;
        let image = graph.input(
            "encoder_features",
            FLOAT,
            vec![batch, height, spatial_width, width.into()],
        )?;
        let queries = graph.input("decoder_queries", FLOAT, vec![batch, queries, width.into()])?;
        let prompt = graph.input("prompt_features", FLOAT, vec![batch, tokens, width.into()])?;
        let mask = graph.input("prompt_mask", DataType::Bool, vec![batch, tokens])?;
        let skips = self.skip_inputs(&mut graph, batch)?;
        let [masks, semantic] = self.forward(
            &mut graph.ops(),
            (&image, None),
            queries,
            &prompt,
            &mask,
            &skips,
        )?;
        graph.output("pred_masks", &masks)?;
        graph.output("semantic_seg", &semantic)?;
        graph.finish()
    }

    pub(super) fn skip_inputs(&self, graph: &mut GraphBuilder, batch: Dim) -> Result<Vec<Value>> {
        (0..self.stages.len())
            .map(|i| {
                let h = graph.symbol(&format!("skip_height_{i}"))?;
                let w = graph.symbol(&format!("skip_width_{i}"))?;
                graph.input(
                    &format!("skip_features.{i}"),
                    FLOAT,
                    vec![batch, self.width.get().into(), h, w],
                )
            })
            .collect()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        (image, prepared): (&Value, Option<(&Value, &Value)>),
        queries: Value,
        prompt: &Value,
        mask: &Value,
        skips: &[Value],
    ) -> Result<[Value; 2]> {
        let width = self.width.get();
        let heads = self.heads.get();
        let c = i64::try_from(width).ok()
            .filter(|_| width.is_multiple_of(8) && width.is_multiple_of(heads) && skips.len() == self.stages.len())
            .ok_or_else(|| MobiusError::InvalidArgument(
                "prompt pixel decoder requires an Int64 width divisible by eight and by the number of heads, and one skip per stage".into(),
            ))?;
        let (shape, rows) = match prepared {
            Some((shape, rows)) => (shape.clone(), rows.clone()),
            None => (op.shape(image)?, op.reshape_to(image, &[0, -1, c])?),
        };
        let query = self.prompt_norm.forward(op, rows.clone())?;
        let bias = prompt_bias(op, mask)?;
        let update = self.prompt_attention.forward(
            op,
            [&query, prompt, prompt],
            heads as i64,
            Some(&bias),
        )?;
        let rows = op.add(&rows, &update)?;
        let pixels = op.onnx("Reshape", &[(&rows).into(), (&shape).into()], &[])?;
        let mut pixels = op.transpose(&pixels, &[0, 3, 1, 2])?;
        for (i, (stage, skip)) in self.stages.iter().zip(skips).enumerate() {
            pixels = op.with_scope(format!("stages/{i}"), |op| stage.forward(op, &pixels, skip))?;
        }
        let instances = conv(op, &pixels, &self.instance, 0)?;
        let semantic = conv(op, &pixels, &self.semantic, 0)?;
        let mut embeddings = queries;
        for (i, layer) in self.mask_embedder.iter().enumerate() {
            embeddings = layer.forward(op, embeddings)?;
            if i < 2 {
                embeddings = Activation::Relu.forward(op, embeddings)?;
            }
        }
        let masks = op.onnx(
            "Einsum",
            &[(&embeddings).into(), (&instances).into()],
            &[("equation", Attribute::String(b"bqc,bchw->bqhw".to_vec()))],
        )?;
        Ok([masks, semantic])
    }
}

pub(super) fn nearest_like(op: &mut OpBuilder<'_>, x: &Value, skip: &Value) -> Result<Value> {
    let sizes = op.shape_span(skip, 2..4)?;
    nearest_resize(op, x, Input::Missing, (&sizes).into())
}
pub(super) fn nearest_resize(
    op: &mut OpBuilder<'_>,
    x: &Value,
    scales: Input<'_>,
    sizes: Input<'_>,
) -> Result<Value> {
    op.onnx(
        "Resize",
        &[x.into(), Input::Missing, scales, sizes],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"nearest".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"asymmetric".to_vec()),
            ),
            ("nearest_mode", Attribute::String(b"floor".to_vec())),
        ],
    )
}

impl PixelDecoderStage {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, skip: &Value) -> Result<Value> {
        let x = nearest_like(op, x, skip)?;
        let x = op.add(&x, skip)?;
        let x = conv(op, &x, &self.conv, 1)?;
        let scale = read_parameter(op, &self.norm[0], FLOAT)?;
        let bias = read_parameter(op, &self.norm[1], FLOAT)?;
        let x = op.onnx(
            "GroupNormalization",
            &[(&x).into(), (&scale).into(), (&bias).into()],
            &[
                ("num_groups", Attribute::Int(8)),
                ("epsilon", Attribute::Float(1e-5)),
            ],
        )?;
        Activation::Relu.forward(op, x)
    }
}

fn conv(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [weight, bias]: &[Parameter; 2],
    padding: i64,
) -> Result<Value> {
    let weight = read_parameter(op, weight, FLOAT)?;
    let bias = read_parameter(op, bias, FLOAT)?;
    op.onnx(
        "Conv",
        &[x.into(), (&weight).into(), (&bias).into()],
        &[("pads", Attribute::Ints(vec![padding; 4]))],
    )
}
