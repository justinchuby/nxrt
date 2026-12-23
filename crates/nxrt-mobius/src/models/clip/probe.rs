//! Learned-query attention pooling over a vision encoder's patch sequence.
use super::{ClipDefinition, ClipModel, VisionProjector, bad, resolve_complete_patches, token_at};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, WeightOrientation, linear, sdpa},
    nn::{LayerNorm, Linear, Mlp, read_parameter, split_last},
};
use nxrt_ir::{DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct ProbePool {
    probe: Parameter,
    qkv_weight: Parameter,
    qkv_bias: Parameter,
    out: Linear,
    norm: LayerNorm,
    mlp: Mlp,
    heads: i64,
    hidden: usize,
}

impl ProbePool {
    pub(super) fn width(&self) -> usize {
        self.hidden
    }

    pub fn new(
        probe: Parameter,
        qkv_weight: Parameter,
        qkv_bias: Parameter,
        out: Linear,
        norm: LayerNorm,
        mlp: Mlp,
        heads: usize,
    ) -> Result<Self> {
        let hidden = out.input_width();
        let width = hidden.checked_mul(3).and_then(|n| i64::try_from(n).ok());
        if width.is_none()
            || heads == 0
            || !hidden.is_multiple_of(heads)
            || out.output_width() != hidden
            || probe.binding().logical_shape != [1, 1, hidden]
            || qkv_weight.binding().logical_shape != [3 * hidden, hidden]
            || qkv_bias.binding().logical_shape != [3 * hidden]
        {
            return Err(bad(
                "attention probe",
                &format!(
                    "requires matching probe, QKV and output widths with {heads} heads over width {hidden}; supply the original pooling geometry"
                ),
            ));
        }
        Ok(Self {
            probe,
            qkv_weight,
            qkv_bias,
            out,
            norm,
            mlp,
            heads: heads as i64,
            hidden,
        })
    }

    pub(super) fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        tokens: &Value,
        visibility: Option<&Value>,
    ) -> Result<Value> {
        let width = self.hidden as i64;
        let weight = read_parameter(op, &self.qkv_weight, FLOAT)?;
        let bias = read_parameter(op, &self.qkv_bias, FLOAT)?;
        let probe = read_parameter(op, &self.probe, FLOAT)?;
        let q_weight = slice(op, &weight, 0, 0, width)?;
        let q_bias = slice(op, &bias, 0, 0, width)?;
        let q = linear(
            op,
            &probe,
            &q_weight,
            Some(&q_bias),
            WeightOrientation::OutputInput,
        )?;
        let kv_weight = slice(op, &weight, 0, width, 3 * width)?;
        let kv_bias = slice(op, &bias, 0, width, 3 * width)?;
        let kv = linear(
            op,
            tokens,
            &kv_weight,
            Some(&kv_bias),
            WeightOrientation::OutputInput,
        )?;
        let [k, v]: [Value; 2] =
            split_last(op, &kv, &[self.hidden; 2])?
                .try_into()
                .map_err(|_| {
                    bad(
                        "attention probe",
                        "expected distinct key and value projections",
                    )
                })?;
        let prefix = slice(op, tokens, 1, 0, 1)?;
        let shape = op.shape(&prefix)?;
        let q = op.onnx("Expand", &[(&q).into(), (&shape).into()], &[])?;
        let q = op.reshape_to(&q, &[-1, 1, width])?;
        let context = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::Packed {
                    query_heads: self.heads,
                    kv_heads: self.heads,
                },
                mask: visibility,
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        let residual = self.out.forward(op, context)?;
        let normalized = self.norm.forward(op, residual.clone())?;
        let update = self.mlp.forward(op, normalized)?;
        let pooled = op.add(&residual, &update)?;
        token_at(op, &pooled, 0)
    }
}

fn slice(op: &mut OpBuilder<'_>, input: &Value, axis: i64, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            input.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}

pub struct ProbeVisionTower {
    backbone: ClipModel,
    extent: usize,
    pooler: Option<ProbePool>,
}

impl ProbeVisionTower {
    pub fn new(
        definition: ClipDefinition,
        pooler: Option<ProbePool>,
        max_layers: usize,
        max_tensors: usize,
    ) -> Result<Self> {
        if !matches!(definition.projector, VisionProjector::EncoderTokens)
            || pooler
                .as_ref()
                .is_some_and(|p| p.hidden != definition.hidden)
        {
            return Err(bad(
                "attention probe",
                "requires an encoder-only backbone matching the probe width",
            ));
        }
        let extent = definition.image_size;
        let backbone = resolve_complete_patches(definition, max_layers, max_tensors)?;
        Ok(Self {
            backbone,
            extent,
            pooler,
        })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("probe_vision");
        let (hidden, pooled) = self.encode_images(&mut graph)?;
        graph.output("last_hidden_state", &hidden)?;
        if let Some(pooled) = pooled {
            graph.output("pooler_output", &pooled)?;
        }
        graph.finish()
    }

    pub(super) fn pooler_width(&self) -> Option<usize> {
        self.pooler.as_ref().map(ProbePool::width)
    }

    pub(super) fn encode_images(&self, graph: &mut GraphBuilder) -> Result<(Value, Option<Value>)> {
        let batch = graph.symbol("images")?;
        let pixel = graph.input(
            "pixel_values",
            FLOAT,
            vec![batch, 3.into(), self.extent.into(), self.extent.into()],
        )?;
        let mut op = graph.ops();
        let hidden = self
            .backbone
            .encoder
            .forward(&mut op, pixel, None)?
            .encoder_features;
        let pooled = self
            .pooler
            .as_ref()
            .map(|pool| pool.encode(&mut op, &hidden, None))
            .transpose()?;
        Ok((hidden, pooled))
    }
}
