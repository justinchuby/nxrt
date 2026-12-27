//! Channel-first waveform denoising primitives. All kernels remain original parameters.
use super::{GroupNorm, SpatialContext, invalid};
use crate::{
    Result,
    builder::{Input, OpBuilder, Parameter, Value},
    models::spatial_prompt_encoder::PromptAttention,
};
use nxrt_ir::Attribute;

pub struct WaveConv {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl WaveConv {
    fn apply(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<(Value, usize)> {
        let [out, _, kernel] = self.weight.binding().logical_shape.as_slice() else {
            return Err(invalid("waveform convolution needs rank-three weights"));
        };
        if *kernel == 0 || kernel.is_multiple_of(2) {
            return Err(invalid("waveform residual kernels require an odd width"));
        }
        let p = i64::try_from(kernel / 2).map_err(|_| invalid("waveform kernel too wide"))?;
        let w = op.parameter(&self.weight)?;
        let b = self.bias.as_ref().map(|v| op.parameter(v)).transpose()?;
        let mut inputs = vec![x.into(), (&w).into()];
        if let Some(v) = &b {
            inputs.push(v.into());
        }
        Ok((
            op.onnx("Conv", &inputs, &[("pads", Attribute::Ints(vec![p, p]))])?,
            *out,
        ))
    }
}

/// Two post-activated convolutions with optional channel projection and self-attention.
pub struct WaveResidual {
    pub projection: Option<WaveConv>,
    pub first: WaveConv,
    pub first_norm: GroupNorm,
    pub second: WaveConv,
    pub second_norm: Option<GroupNorm>,
    pub attention: Option<(GroupNorm, PromptAttention, usize)>,
}

impl WaveResidual {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
    ) -> Result<Value> {
        let skip = match &self.projection {
            Some(p) => p.apply(op, x)?.0,
            None => x.clone(),
        };
        let (y, c) = self.first.apply(op, x)?;
        let y = self.first_norm.forward(op, ctx, &y, c)?;
        let y = op.unary("Gelu", &y)?;
        let (mut y, c) = self.second.apply(op, &y)?;
        if let Some(norm) = &self.second_norm {
            y = norm.forward(op, ctx, &y, c)?;
            y = op.unary("Gelu", &y)?;
        }
        let mut y = op.add(&y, &skip)?;
        if let Some((norm, attention, heads)) = &self.attention {
            if *heads == 0 || !c.is_multiple_of(*heads) {
                return Err(invalid("waveform attention heads must divide channels"));
            }
            let rows = norm.forward(op, ctx, &y, c)?;
            let rows = op.transpose(&rows, &[0, 2, 1])?;
            let heads = i64::try_from(*heads).map_err(|_| invalid("too many waveform heads"))?;
            let update = attention.forward(op, [&rows; 3], heads, None)?;
            let update = op.transpose(&update, &[0, 2, 1])?;
            y = op.add(&y, &update)?;
        }
        Ok(y)
    }
}

/// Apply an eight-tap interpolation filter independently to each channel.
/// Folding channels into the batch avoids expanding the filter to a diagonal tensor.
pub fn resample(
    op: &mut OpBuilder<'_>,
    x: &Value,
    kernel: &Parameter,
    channels: usize,
    up: bool,
) -> Result<Value> {
    let c = i64::try_from(channels).map_err(|_| invalid("too many waveform channels"))?;
    if c == 0 || kernel.binding().logical_shape != [8] {
        return Err(invalid("expected channels and an eight-tap filter"));
    }
    let signal = op.onnx("Reshape", &[x.into(), Input::Ints(&[-1, 1, 0])], &[])?;
    let p = if up { 2 } else { 3 };
    let padded = op.onnx(
        "Pad",
        &[(&signal).into(), Input::Ints(&[0, 0, p, 0, 0, p])],
        &[("mode", Attribute::String(b"reflect".to_vec()))],
    )?;
    let w = op.parameter(kernel)?;
    let w = op.onnx("Reshape", &[(&w).into(), Input::Ints(&[1, 1, 8])], &[])?;
    let mut attrs = vec![("strides", Attribute::Ints(vec![2]))];
    if up {
        attrs.push(("pads", Attribute::Ints(vec![7, 7])));
    }
    let filtered = op.onnx(
        if up { "ConvTranspose" } else { "Conv" },
        &[(&padded).into(), (&w).into()],
        &attrs,
    )?;
    op.onnx(
        "Reshape",
        &[(&filtered).into(), Input::Ints(&[-1, c, 0])],
        &[],
    )
}
