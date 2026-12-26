//! Stateless convolutional feature stem and bidirectional pre-norm Transformer.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    functional::{self, ConvGeometry},
    nn::{self, Activation, LayerNorm},
};
use nxrt_ir::{Attribute, DataType};

mod lengths;
pub mod projector;

use lengths::{encoder_lengths, prefix_mask};

pub struct FeatureConvolution {
    pub weight: Parameter,
    pub bias: Parameter,
    pub stride: i64,
    pub padding: i64,
    pub activation: Activation,
}

impl FeatureConvolution {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, dtype: DataType) -> Result<Value> {
        let weight = nn::read_parameter(op, &self.weight, dtype)?;
        let bias = nn::read_parameter(op, &self.bias, dtype)?;
        let x = functional::conv(
            op,
            x,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &[self.stride],
                dilations: &[1],
                pads_begin: &[self.padding],
                pads_end: &[self.padding],
                groups: 1,
            },
        )?;
        activate(op, x, dtype, self.activation)
    }
}

pub struct Projection {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl Projection {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, dtype: DataType) -> Result<Value> {
        let weight = nn::read_parameter(op, &self.weight, dtype)?;
        let bias = self
            .bias
            .as_ref()
            .map(|p| nn::read_parameter(op, p, dtype))
            .transpose()?;
        let mut inputs = vec![x.into(), (&weight).into()];
        inputs.extend(bias.as_ref().map(Input::Value));
        // Bias belongs to the same Gemm so narrow activations round only after the affine map.
        op.onnx("Gemm", &inputs, &[("transB", Attribute::Int(1))])
    }
}

pub struct PreNormBlock {
    /// Affine normalization computed in Float32, then rounded to the activation type.
    pub attention_norm: LayerNorm,
    pub query: Projection,
    pub key: Projection,
    pub value: Projection,
    pub attention_output: Projection,
    pub feed_forward_norm: LayerNorm,
    pub up: Projection,
    pub down: Projection,
    pub activation: Activation,
}

pub struct MelTransformerEncoder {
    pub mel_bins: usize,
    pub mel_frames: usize,
    pub num_heads: usize,
    pub dtype: DataType,
    pub stem: Vec<FeatureConvolution>,
    /// Full additive position table in `[sequence, hidden]` order.
    pub positions: Parameter,
    pub layers: Vec<PreNormBlock>,
    /// Affine normalization computed in Float32, then rounded to the activation type.
    pub final_norm: LayerNorm,
    /// Optional symmetric clip at the end of each block, after both residual additions.
    pub block_clip: Option<f32>,
}

impl MelTransformerEncoder {
    /// `[batch, mel_bins, mel_frames]` → `[batch, sequence, hidden]`.
    pub fn build(
        &self,
        input_name: &str,
        output_name: &str,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        self.build_impl(input_name, output_name, None, None, limits)
    }

    /// Apply a binary mel-frame mask to attention keys, then pool pairs before final norm.
    pub fn build_with_pooled_mask(
        &self,
        input_name: &str,
        output_name: &str,
        mask_name: &str,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        self.build_impl(input_name, output_name, Some(mask_name), None, limits)
    }

    /// Encode whole clips, then project every complete frame group.
    pub fn build_projected(
        &self,
        input_name: &str,
        output_name: &str,
        projector: &projector::PackedFrameProjector,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        if self.positions.binding().logical_shape
            != [projector.frames.get(), projector.frame_width.get()]
            || self.dtype != projector.dtype
        {
            return Err(invalid(
                "audio encoder and frame projector must agree on frame count, width and dtype",
            ));
        }
        self.build_impl(input_name, output_name, None, Some(projector), limits)
    }

    fn build_impl(
        &self,
        input_name: &str,
        output_name: &str,
        pooled_mask: Option<&str>,
        projector: Option<&projector::PackedFrameProjector>,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        let &[positions, hidden] = self.positions.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "position table must have [sequence, hidden] geometry",
            ));
        };
        if positions == 0
            || hidden == 0
            || self.num_heads == 0
            || !hidden.is_multiple_of(self.num_heads)
            || self.mel_bins == 0
            || self.mel_frames == 0
            || !matches!(
                self.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
            || self.block_clip.is_some_and(|x| !x.is_finite() || x <= 0.)
        {
            return Err(invalid(format!(
                "expected positive mel/position geometry, hidden width {hidden} divisible by heads {}, a supported float dtype ({:?}) and optional finite positive block clip ({:?})",
                self.num_heads, self.dtype, self.block_clip
            )));
        }
        let onnx_size = |n| i64::try_from(n).map_err(|_| invalid("hidden geometry exceeds Int64"));
        let heads = onnx_size(self.num_heads)?;
        let head_width = onnx_size(hidden / self.num_heads)?;
        let hidden = onnx_size(hidden)?;
        let scale = (head_width as f64).sqrt().recip() as f32;
        let dtype = self.dtype;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let mut x = graph.input(
            input_name,
            dtype,
            vec![batch, self.mel_bins.into(), self.mel_frames.into()],
        )?;
        if pooled_mask.is_some()
            && (positions < 2 || positions.checked_mul(2) != Some(self.mel_frames))
        {
            return Err(invalid(
                "masked pooling requires at least two encoded positions and exactly twice as many mel frames",
            ));
        }
        let mask = pooled_mask
            .map(|name| graph.input(name, DataType::Int64, vec![batch, self.mel_frames.into()]))
            .transpose()?;
        let mut op = graph.ops();
        let keep = mask
            .map(|mask| -> Result<Value> {
                let lengths = encoder_lengths(&mut op, &mask)?;
                let keep = prefix_mask(&mut op, &lengths, positions)?;
                op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[1, 2])], &[])
            })
            .transpose()?;
        for conv in &self.stem {
            x = conv.forward(&mut op, &x, dtype)?;
        }
        x = op.transpose(&x, &[0, 2, 1])?;
        let position_dtype = if self.positions.binding().storage_dtype == DataType::Float32 {
            DataType::Float32
        } else {
            dtype
        };
        let position_table = nn::read_parameter(&mut op, &self.positions, position_dtype)?;
        let position_input = op.cast(&x, position_dtype)?;
        x = op.add(&position_input, &position_table)?;
        x = cast_back(&mut op, x, dtype)?;

        let clip = self
            .block_clip
            .map(|limit| -> Result<_> {
                let bound = |op: &mut OpBuilder<'_>, value| {
                    op.onnx(
                        "Cast",
                        &[Input::F32(value)],
                        &[("to", Attribute::Int(i64::from(dtype.to_onnx())))],
                    )
                };
                Ok((bound(&mut op, -limit)?, bound(&mut op, limit)?))
            })
            .transpose()?;
        let split_heads = |op: &mut OpBuilder<'_>, x: &Value, permutation: &[i64]| {
            let x = op.reshape_to(x, &[0, 0, heads, head_width])?;
            op.transpose(&x, permutation)
        };
        for block in &self.layers {
            let normed = normalize(&mut op, &block.attention_norm, &x, dtype)?;
            let q = block.query.forward(&mut op, &normed, dtype)?;
            // Scale and round Q before the dot product, not the attention scores after it.
            let q = op.cast(&q, DataType::Float32)?;
            let q = op.onnx("Mul", &[(&q).into(), Input::F32(scale)], &[])?;
            let q = cast_back(&mut op, q, dtype)?;
            let k = block.key.forward(&mut op, &normed, dtype)?;
            let v = block.value.forward(&mut op, &normed, dtype)?;
            let q = split_heads(&mut op, &q, &[0, 2, 1, 3])?;
            let k = split_heads(&mut op, &k, &[0, 2, 3, 1])?;
            let v = split_heads(&mut op, &v, &[0, 2, 1, 3])?;
            let scores = op.matmul(&q, &k)?;
            let mut scores = op.cast(&scores, DataType::Float32)?;
            if let Some(keep) = &keep {
                scores = op.onnx(
                    "Where",
                    &[keep.into(), (&scores).into(), Input::F32(f32::NEG_INFINITY)],
                    &[],
                )?;
            }
            let probabilities = op.onnx(
                "Softmax",
                &[(&scores).into()],
                &[("axis", Attribute::Int(-1))],
            )?;
            let probabilities = cast_back(&mut op, probabilities, dtype)?;
            let attended = op.matmul(&probabilities, &v)?;
            let attended = op.transpose(&attended, &[0, 2, 1, 3])?;
            let attended = op.reshape_to(&attended, &[0, 0, hidden])?;
            let attended = block.attention_output.forward(&mut op, &attended, dtype)?;
            x = op.add(&x, &attended)?;

            let normed = normalize(&mut op, &block.feed_forward_norm, &x, dtype)?;
            let expanded = block.up.forward(&mut op, &normed, dtype)?;
            let activated = activate(&mut op, expanded, dtype, block.activation)?;
            let contracted = block.down.forward(&mut op, &activated, dtype)?;
            x = op.add(&x, &contracted)?;
            if let Some((low, high)) = &clip {
                x = op.onnx("Clip", &[(&x).into(), low.into(), high.into()], &[])?;
            }
        }
        if pooled_mask.is_some() {
            let x_wide = op.cast(&x, DataType::Float32)?;
            let x_wide = op.transpose(&x_wide, &[0, 2, 1])?;
            let pooled = op.onnx(
                "AveragePool",
                &[(&x_wide).into()],
                &[
                    ("kernel_shape", Attribute::Ints(vec![2])),
                    ("strides", Attribute::Ints(vec![2])),
                ],
            )?;
            let pooled = op.transpose(&pooled, &[0, 2, 1])?;
            x = cast_back(&mut op, pooled, dtype)?;
        }
        let x = normalize(&mut op, &self.final_norm, &x, dtype)?;
        let x = if let Some(projector) = projector {
            projector.forward(&mut op, x)?
        } else {
            x
        };
        graph.output(output_name, &x)?;
        graph.finish_component()
    }
}

fn cast_back(op: &mut OpBuilder<'_>, x: Value, dtype: DataType) -> Result<Value> {
    if dtype == DataType::Float32 {
        Ok(x)
    } else {
        op.cast(&x, dtype)
    }
}

fn activate(
    op: &mut OpBuilder<'_>,
    x: Value,
    dtype: DataType,
    activation: Activation,
) -> Result<Value> {
    let wide = op.cast(&x, DataType::Float32)?;
    let activated = activation.forward(op, wide)?;
    cast_back(op, activated, dtype)
}

fn normalize(
    op: &mut OpBuilder<'_>,
    norm: &LayerNorm,
    x: &Value,
    dtype: DataType,
) -> Result<Value> {
    let wide = op.cast(x, DataType::Float32)?;
    let normalized = norm.forward(op, wide)?;
    cast_back(op, normalized, dtype)
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("mel Transformer encoder: {message}"))
}
