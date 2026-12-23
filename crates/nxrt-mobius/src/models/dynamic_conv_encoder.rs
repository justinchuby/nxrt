//! Bidirectional post-norm encoder block mixing projected self-attention
//! with content-dependent, head-wise convolution over the same token rows.

use super::{EncoderFfn, NonCausalEncoder, NormSpec, bad};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

#[derive(Clone, Debug)]
pub struct DynamicConvEncoderLayer {
    pub heads: usize,
    pub head_width: usize,
    pub kernel_size: usize,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub depthwise_key: String,
    pub pointwise_key: String,
    pub convolution_key_bias: String,
    pub kernel_projection: LinearWeights,
    pub convolution_value: LinearWeights,
    pub output: LinearWeights,
    pub attention_norm: NormSpec,
    pub ffn: EncoderFfn,
    pub output_norm: NormSpec,
}

impl NonCausalEncoder {
    pub(super) fn dynamic_conv_layer(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &DynamicConvEncoderLayer,
        hidden_rows: &Value,
        positions: &Value,
        key_mask: Option<&Value>,
    ) -> Result<Value> {
        let hidden = self.def.hidden;
        let DynamicConvEncoderLayer {
            heads,
            head_width,
            kernel_size,
            ..
        } = *layer;
        let projected = hidden / 2;
        if heads == 0
            || head_width == 0
            || heads.checked_mul(head_width) != Some(projected)
            || !hidden.is_multiple_of(2)
            || kernel_size == 0
            || kernel_size.is_multiple_of(2)
            || i64::try_from(hidden).is_err()
            || i64::try_from(kernel_size).is_err()
        {
            return Err(bad(format!(
                "dynamic convolution needs two equal projected branches (hidden={hidden}, heads={heads}, head_width={head_width}) and a positive odd kernel, got kernel_size={kernel_size}"
            )));
        }
        let depthwise = self.param(&layer.depthwise_key)?;
        let pointwise = self.param(&layer.pointwise_key)?;
        let bias = self.param(&layer.convolution_key_bias)?;
        for (parameter, expected) in [
            (&depthwise, &[hidden, 1, kernel_size][..]),
            (&pointwise, &[projected, hidden, 1][..]),
            (&bias, &[projected, 1][..]),
        ] {
            let binding = parameter.binding();
            if binding.logical_shape != expected {
                return Err(bad(format!(
                    "dynamic convolution parameter {:?} has shape {:?}, expected {expected:?}",
                    binding.name, binding.logical_shape
                )));
            }
        }
        let (h, d, k) = (heads as i64, head_width as i64, kernel_size as i64);
        let radius = k / 2;

        let query = self
            .make_linear(&layer.query)?
            .forward(op, hidden_rows.clone())?;
        let key = self
            .make_linear(&layer.key)?
            .forward(op, hidden_rows.clone())?;
        let value = self
            .make_linear(&layer.value)?
            .forward(op, hidden_rows.clone())?;
        let q = op.reshape_to(&query, &[0, 0, h, d])?;
        let k_attn = op.reshape_to(&key, &[0, 0, h, d])?;
        let v = op.reshape_to(&value, &[0, 0, h, d])?;
        let q = op.transpose(&q, &[0, 2, 1, 3])?;
        let k_attn = op.transpose(&k_attn, &[0, 2, 3, 1])?;
        let v = op.transpose(&v, &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &k_attn)?;
        let mut scores = op.onnx(
            "Div",
            &[
                (&scores).into(),
                Input::F32((head_width as f64).sqrt() as f32),
            ],
            &[],
        )?;
        if let Some(mask) = key_mask {
            // A finite additive penalty preserves eager softmax on all-masked rows.
            let bias = op.onnx(
                "Where",
                &[mask.into(), Input::F32(0.), Input::F32(f32::MIN)],
                &[],
            )?;
            scores = op.add(&scores, &bias)?;
        }
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let attended = op.matmul(&probs, &v)?;
        let attended = op.transpose(&attended, &[0, 2, 1, 3])?;

        let depthwise = read_parameter(op, &depthwise, DataType::Float32)?;
        let pointwise = read_parameter(op, &pointwise, DataType::Float32)?;
        let bias = read_parameter(op, &bias, DataType::Float32)?;
        let channels_first = op.transpose(hidden_rows, &[0, 2, 1])?;
        let local = op.onnx(
            "Conv",
            &[(&channels_first).into(), (&depthwise).into()],
            &[
                ("pads", Attribute::Ints(vec![radius, radius])),
                ("group", Attribute::Int(hidden as i64)),
            ],
        )?;
        let local = op.onnx("Conv", &[(&local).into(), (&pointwise).into()], &[])?;
        let local = op.add(&local, &bias)?;
        let local = op.transpose(&local, &[0, 2, 1])?;
        let gated = op.mul(&local, &query)?;
        let kernels = self
            .make_linear(&layer.kernel_projection)?
            .forward(op, gated)?;
        let kernels = op.reshape_to(&kernels, &[0, 0, h, k, 1])?;
        let kernels = op.onnx(
            "Softmax",
            &[(&kernels).into()],
            &[("axis", Attribute::Int(3))],
        )?;

        let values = self
            .make_linear(&layer.convolution_value)?
            .forward(op, hidden_rows.clone())?;
        // Pad *after* the biased value projection. The attention mask never
        // modifies the value windows or the convolution used to form kernels.
        let padded = op.onnx(
            "Pad",
            &[(&values).into(), Input::Ints(&[0, radius, 0, 0, radius, 0])],
            &[],
        )?;
        let offsets = op.onnx("Range", &[Input::I64(0), Input::I64(k), Input::I64(1)], &[])?;
        let starts = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1])], &[])?;
        let indices = op.add(&starts, &offsets)?;
        let windows = op.onnx(
            "Gather",
            &[(&padded).into(), (&indices).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let windows = op.reshape_to(&windows, &[0, 0, k, h, d])?;
        let windows = op.transpose(&windows, &[0, 1, 3, 4, 2])?;
        let filtered = op.matmul(&windows, &kernels)?;
        let filtered = op.onnx("Squeeze", &[(&filtered).into(), Input::Ints(&[-1])], &[])?;

        let mixed = op.onnx(
            "Concat",
            &[(&attended).into(), (&filtered).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let mixed = op.reshape_to(&mixed, &[0, 0, hidden as i64])?;
        let mixed = self.make_linear(&layer.output)?.forward(op, mixed)?;
        let residual = op.add(hidden_rows, &mixed)?;
        let rows = self.apply_norm(op, &layer.attention_norm, residual)?;
        let ffn = self.apply_ffn(op, &layer.ffn, rows.clone())?;
        let residual = op.add(&rows, &ffn)?;
        self.apply_norm(op, &layer.output_norm, residual)
    }
}
