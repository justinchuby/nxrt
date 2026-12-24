//! Stateless rotary attention over stacked acoustic frames or upsampled encoder states.
use super::{
    clip::{AttentionWeights, NormWeights},
    dense::{Rotary, RotaryLayout},
    patch_token_encoder::{Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::Activation,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub enum FrameStem {
    Stack {
        bins: usize,
        factor: usize,
        projection: LinearWeights,
    },
    Embeddings,
    Upsample {
        factor: usize,
        weight: String,
        bias: String,
        residual_scale: f32,
    },
}

pub struct RotaryFrameBlock {
    pub attention_norm: NormWeights,
    pub qkv: AttentionWeights,
    pub output: LinearWeights,
    pub query_key_norm: Option<(NormWeights, NormWeights)>,
    pub mlp_norm: NormWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}

pub struct RotaryFrameEncoder {
    pub hidden: usize,
    pub heads: usize,
    pub head_width: usize,
    pub rotary_width: usize,
    pub theta: f32,
    pub activation: Activation,
    pub stem: FrameStem,
    pub input_norm: NormWeights,
    pub output_norm: NormWeights,
    pub blocks: Vec<RotaryFrameBlock>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}
fn gather_extent(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    let shape = op.shape(x)?;
    op.onnx(
        "Gather",
        &[(&shape).into(), Input::I64(axis)],
        &[("axis", Attribute::Int(0))],
    )
}

impl RotaryFrameEncoder {
    fn frames(
        &self,
        op: &mut OpBuilder<'_>,
        w: &Weights<'_>,
        x: Value,
        mask: Option<Value>,
    ) -> Result<(Value, Option<Value>)> {
        match &self.stem {
            FrameStem::Stack {
                bins,
                factor,
                projection,
            } => {
                let size = gather_extent(op, &x, 1)?;
                let factor = dim(*factor)?;
                let width = dim(*bins)?
                    .checked_mul(factor)
                    .ok_or_else(|| invalid("stacked frame width exceeds Int64"))?;
                let negative = op.unary("Neg", &size)?;
                let padding = op.onnx("Mod", &[(&negative).into(), Input::I64(factor)], &[])?;
                let padding = unsqueeze(op, &padding, &[0])?;
                let pads = op.onnx(
                    "Concat",
                    &[
                        Input::Ints(&[0, 0, 0, 0]),
                        (&padding).into(),
                        Input::Ints(&[0]),
                    ],
                    &[("axis", Attribute::Int(0))],
                )?;
                let x = op.onnx("Pad", &[(&x).into(), (&pads).into()], &[])?;
                let x = op.reshape_to(&x, &[0, -1, width])?;
                let mask = mask
                    .as_ref()
                    .map(|mask| {
                        op.onnx(
                            "Slice",
                            &[
                                mask.into(),
                                Input::Ints(&[0]),
                                Input::Ints(&[i64::MAX]),
                                Input::Ints(&[1]),
                                Input::Ints(&[factor]),
                            ],
                            &[],
                        )
                    })
                    .transpose()?;
                Ok((w.linear(op, projection, x)?, mask))
            }
            FrameStem::Embeddings => Ok((x, mask)),
            FrameStem::Upsample {
                factor,
                weight,
                bias,
                ..
            } => {
                let factor = dim(*factor)?;
                let weight = w.read(op, weight)?;
                let bias = w.read(op, bias)?;
                let x = op.transpose(&x, &[0, 2, 1])?;
                let x = op.onnx(
                    "ConvTranspose",
                    &[(&x).into(), (&weight).into(), (&bias).into()],
                    &[("strides", Attribute::Ints(vec![factor]))],
                )?;
                let x = op.transpose(&x, &[0, 2, 1])?;
                let mask = mask
                    .as_ref()
                    .map(|mask| -> Result<_> {
                        let mask = unsqueeze(op, mask, &[-1])?;
                        let mask =
                            op.onnx("Tile", &[(&mask).into(), Input::Ints(&[1, 1, factor])], &[])?;
                        op.reshape_to(&mask, &[0, -1])
                    })
                    .transpose()?;
                Ok((x, mask))
            }
        }
    }

    /// Optional explicit position IDs are already in output-frame order. The
    /// optional Int64 keep mask always corresponds to the original input rows.
    pub fn build(&self, masked: bool, explicit_positions: bool, limits: Limits) -> Result<Graph> {
        let heads = dim(self.heads)?;
        let head = dim(self.head_width)?;
        let width = dim(self.rotary_width)?;
        let packed = heads
            .checked_mul(head)
            .ok_or_else(|| invalid("attention width exceeds Int64"))?;
        if width > head
            || width % 2 != 0
            || !self.theta.is_finite()
            || self.theta <= 0.
            || self.blocks.is_empty()
        {
            return Err(invalid(
                "rotary frame encoder requires nonempty blocks and a valid even rotary width, head width, and theta",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("input_frames")?;
        let (input_name, input_width) = match &self.stem {
            FrameStem::Stack { bins, .. } => ("input_features", *bins),
            FrameStem::Embeddings | FrameStem::Upsample { .. } => ("inputs_embeds", self.hidden),
        };
        let input = graph.input(
            input_name,
            DataType::Float32,
            vec![batch, frames, input_width.into()],
        )?;
        let mask = masked
            .then(|| graph.input("attention_mask", DataType::Int64, vec![batch, frames]))
            .transpose()?;
        let positions = if explicit_positions {
            let encoded = graph.symbol("encoded_frames")?;
            Some(graph.input("position_ids", DataType::Int64, vec![batch, encoded])?)
        } else {
            None
        };
        let w = Weights {
            tensors: &self.tensors,
            epsilon: 1e-5,
        };
        let op = &mut graph.ops();
        let (source, mask) = self.frames(op, &w, input, mask)?;
        let positions = match positions {
            Some(positions) => positions,
            None => {
                let size = gather_extent(op, &source, 1)?;
                let positions = op.onnx(
                    "Range",
                    &[Input::I64(0), (&size).into(), Input::I64(1)],
                    &[],
                )?;
                let positions = unsqueeze(op, &positions, &[0])?;
                // RotaryEmbedding's per-row caches must match the input batch.
                let shape = op.onnx("Shape", &[(&source).into()], &[("end", Attribute::Int(2))])?;
                op.onnx("Expand", &[(&positions).into(), (&shape).into()], &[])?
            }
        };
        let rope = Rotary::new(
            self.rotary_width,
            f64::from(self.theta),
            1.,
            RotaryLayout::SplitHalves,
            None,
            1.,
        )?;
        let (cos, sin) = rope.phases(op, &positions)?;
        let mask = mask
            .as_ref()
            .map(|m| -> Result<_> {
                let visible = op.cast(m, DataType::Bool)?;
                unsqueeze(op, &visible, &[1, 2])
            })
            .transpose()?;
        let mut x = w.norm(op, &self.input_norm, source.clone())?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("encoder/{i}"), |op| {
                let normalized = w.norm(op, &b.attention_norm, x.clone())?;
                let [q, k, v] = match &b.qkv {
                    AttentionWeights::Separate { query, key, value } => [
                        w.linear(op, query, normalized.clone())?,
                        w.linear(op, key, normalized.clone())?,
                        w.linear(op, value, normalized)?,
                    ],
                    AttentionWeights::Fused { qkv } => {
                        let qkv = w.linear(op, qkv, normalized)?;
                        op.onnx_multi(
                            "Split",
                            3,
                            &[(&qkv).into(), Input::Ints(&[packed; 3])],
                            &[("axis", Attribute::Int(-1))],
                        )?
                        .try_into()
                        .map_err(|_| invalid("expected three original QKV projection segments"))?
                    }
                };
                let mut split = |projected: Value, norm: Option<&NormWeights>| {
                    let projected = op.reshape_to(&projected, &[0, -1, heads, head])?;
                    let projected = if let Some(norm) = norm {
                        w.norm(op, norm, projected)?
                    } else {
                        projected
                    };
                    op.transpose(&projected, &[0, 2, 1, 3])
                };
                let q = split(q, b.query_key_norm.as_ref().map(|norms| &norms.0))?;
                let k = split(k, b.query_key_norm.as_ref().map(|norms| &norms.1))?;
                let v = split(v, None)?;
                let q = rope.rotate(op, &q, &cos, &sin, self.heads)?;
                let k = rope.rotate(op, &k, &cos, &sin, self.heads)?;
                let mut inputs = vec![(&q).into(), (&k).into(), (&v).into()];
                if let Some(mask) = &mask {
                    inputs.push(mask.into());
                }
                let attended = op.onnx("Attention", &inputs, &[])?;
                let attended = op.transpose(&attended, &[0, 2, 1, 3])?;
                let attended = op.reshape_to(&attended, &[0, -1, packed])?;
                let update = w.linear(op, &b.output, attended)?;
                let x = op.add(&x, &update)?;
                let norm = w.norm(op, &b.mlp_norm, x.clone())?;
                let expanded = w.linear(op, &b.up, norm)?;
                let activated = self.activation.forward(op, expanded)?;
                let update = w.linear(op, &b.down, activated)?;
                op.add(&x, &update)
            })?;
        }
        let mut output = w.norm(op, &self.output_norm, x)?;
        if let FrameStem::Upsample { residual_scale, .. } = &self.stem {
            let update = op.onnx("Mul", &[(&output).into(), Input::F32(*residual_scale)], &[])?;
            output = op.add(&source, &update)?;
        }
        graph.output("last_hidden_state", &output)?;
        graph.finish()
    }
}
