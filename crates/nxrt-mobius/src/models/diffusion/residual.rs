//! NCHW residual layers shared by conditional denoisers and latent decoders.
use super::invalid;
use crate::{
    Result,
    builder::{Module, OpBuilder, Value},
    component::TensorBinding,
    models::{
        absolute_seq2seq::unsqueeze,
        spatial_conv::{SpatialProjection, shaped_parameter},
    },
    nn::{Activation, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType};
use std::collections::BTreeMap;

/// A single namespace of original parameters for a spatial component.
pub struct SpatialContext<'a> {
    pub tensors: &'a BTreeMap<String, TensorBinding>,
    pub dtype: DataType,
}

impl SpatialContext<'_> {
    pub(super) fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &SpatialProjection,
        x: &Value,
        channels: usize,
        kernel: usize,
    ) -> Result<(Value, usize)> {
        if layer.groups != 1
            || layer.stride != 1
            || layer.padding != kernel / 2
            || !self
                .tensors
                .get(&layer.weight)
                .is_some_and(|w| w.logical_shape.get(2..) == Some(&[kernel, kernel]))
        {
            return Err(invalid(format!(
                "{} must be a stride-one {kernel}x{kernel} spatial projection with matching padding; check the block weights",
                layer.weight
            )));
        }
        layer.forward_typed(op, self.tensors, x, channels, self.dtype)
    }
}

pub struct GroupNorm {
    pub scale: String,
    pub bias: String,
    pub groups: usize,
    pub epsilon: f32,
}

impl GroupNorm {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
    ) -> Result<Value> {
        if self.groups == 0
            || channels == 0
            || !channels.is_multiple_of(self.groups)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(format!(
                "{}: check group count {} against {channels} channels and positive epsilon {}",
                self.scale, self.groups, self.epsilon
            )));
        }
        let groups = i64::try_from(self.groups)
            .map_err(|_| invalid("group count exceeds Int64; reduce the group count"))?;
        let scale = read_parameter(
            op,
            &shaped_parameter(ctx.tensors, &self.scale, &[channels])?,
            ctx.dtype,
        )?;
        let bias = read_parameter(
            op,
            &shaped_parameter(ctx.tensors, &self.bias, &[channels])?,
            ctx.dtype,
        )?;
        op.onnx(
            "GroupNormalization",
            &[x.into(), (&scale).into(), (&bias).into()],
            &[
                ("num_groups", Attribute::Int(groups)),
                ("epsilon", Attribute::Float(self.epsilon)),
            ],
        )
    }
}

pub enum ResidualConvs {
    Dense([SpatialProjection; 2]),
    /// Bias-free depthwise 3x3 and pointwise 1x1 pairs.
    Separable([(String, String); 2]),
}
impl ResidualConvs {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        c: usize,
        index: usize,
    ) -> Result<(Value, usize)> {
        match self {
            Self::Dense(pair) => ctx.conv(op, &pair[index], x, c, 3),
            Self::Separable(pair) => {
                let (depth, point) = &pair[index];
                let out = ctx
                    .tensors
                    .get(point)
                    .and_then(|p| p.logical_shape.first())
                    .copied()
                    .ok_or_else(|| invalid("missing pointwise projection"))?;
                let w = read_parameter(
                    op,
                    &shaped_parameter(ctx.tensors, depth, &[c, 1, 3, 3])?,
                    ctx.dtype,
                )?;
                let y = op.onnx(
                    "Conv",
                    &[x.into(), (&w).into()],
                    &[
                        ("group", Attribute::Int(c as i64)),
                        ("pads", Attribute::Ints(vec![1; 4])),
                    ],
                )?;
                let w = read_parameter(
                    op,
                    &shaped_parameter(ctx.tensors, point, &[out, c, 1, 1])?,
                    ctx.dtype,
                )?;
                Ok((op.onnx("Conv", &[(&y).into(), (&w).into()], &[])?, out))
            }
        }
    }
}

/// Two pre-activation convolutions with an optional additive time projection.
pub struct ResidualBlock {
    pub norms: [GroupNorm; 2],
    pub convolutions: ResidualConvs,
    pub time: Option<Linear>,
    pub shortcut: Option<SpatialProjection>,
}

impl ResidualBlock {
    /// The time embedding is activated once by the caller for all residual blocks.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
        activated_time: Option<&Value>,
    ) -> Result<(Value, usize)> {
        let h = self.norms[0].forward(op, ctx, x, channels)?;
        let h = Activation::Silu.forward(op, h)?;
        let (mut h, width) = self.convolutions.apply(op, ctx, &h, channels, 0)?;
        match (&self.time, activated_time) {
            (Some(linear), Some(time)) if linear.output_width() == width => {
                let t = linear.forward(op, time.clone())?;
                let t = unsqueeze(op, &t, &[2, 3])?;
                h = op.add(&h, &t)?;
            }
            (None, None) => (),
            _ => {
                return Err(invalid(format!(
                    "time conditioning must match the {width}-channel residual projection; supply both time input and projection or neither"
                )));
            }
        }
        let h = self.norms[1].forward(op, ctx, &h, width)?;
        let h = Activation::Silu.forward(op, h)?;
        let (h, out) = self.convolutions.apply(op, ctx, &h, width, 1)?;
        let (skip, skip_width) = match &self.shortcut {
            Some(projection) => ctx.conv(op, projection, x, channels, 1)?,
            None => (x.clone(), channels),
        };
        if skip_width != out
            || (matches!(self.convolutions, ResidualConvs::Dense(_)) && width != out)
        {
            return Err(invalid(format!(
                "residual output {out} and shortcut {skip_width} must agree after projection from width {width}; check the shortcut and convolution dimensions"
            )));
        }
        Ok((op.add(&h, &skip)?, out))
    }
}
