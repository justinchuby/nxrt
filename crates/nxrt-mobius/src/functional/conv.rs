use std::borrow::Cow;

use nxrt_ir::Attribute;
use nxrt_shape_inference::DimExpr;

use crate::{
    MobiusError, Result,
    builder::{OpBuilder, Operator, Value},
};

/// Explicit geometry, with one entry per spatial axis in each slice.
#[derive(Clone, Copy, Debug)]
pub struct ConvGeometry<'a> {
    pub strides: &'a [i64],
    pub dilations: &'a [i64],
    pub pads_begin: &'a [i64],
    pub pads_end: &'a [i64],
    pub groups: i64,
}

/// Shape facts and node emission for [`conv`] in the caller's opset-29 graph.
pub trait ConvOps {
    type Value;

    /// Reject unbound values; return `None` when the tensor rank is unknown.
    fn conv_shape(&self, value: &Self::Value) -> Result<Option<Cow<'_, [DimExpr]>>>;

    /// Emit the supplied standard node with the input's element type.
    fn emit_conv(
        &mut self,
        input: &Self::Value,
        weight: &Self::Value,
        bias: Option<&Self::Value>,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Self::Value>;
}

/// Emit standard forward Conv over batched `[N, C, spatial...]` input and
/// `[M, C / groups, kernel...]` weight, with optional `[M]` bias.
///
/// The caller binds operands in one compute type and resolves padding and
/// spatial defaults. Known ranks and extents are validated; unknown ranks and
/// symbolic extents can be refined later. An unknown-rank input must be batched
/// when its shape resolves.
pub fn conv<G: ConvOps>(
    graph: &mut G,
    input: &G::Value,
    weight: &G::Value,
    bias: Option<&G::Value>,
    geometry: ConvGeometry<'_>,
) -> Result<G::Value> {
    {
        let x = graph.conv_shape(input)?;
        let w = graph.conv_shape(weight)?;
        let b = match bias {
            Some(bias) => graph.conv_shape(bias)?,
            None => None,
        };
        validate(x.as_deref(), w.as_deref(), b.as_deref(), geometry)?;
    }

    let pads = [geometry.pads_begin, geometry.pads_end].concat();
    graph.emit_conv(
        input,
        weight,
        bias,
        Operator::onnx("Conv"),
        &[
            ("strides", Attribute::Ints(geometry.strides.to_vec())),
            ("pads", Attribute::Ints(pads)),
            ("dilations", Attribute::Ints(geometry.dilations.to_vec())),
            ("group", Attribute::Int(geometry.groups)),
        ],
    )
}

fn validate(
    x: Option<&[DimExpr]>,
    w: Option<&[DimExpr]>,
    bias: Option<&[DimExpr]>,
    g: ConvGeometry<'_>,
) -> Result<()> {
    let spatial = w
        .or(x)
        .map_or(g.strides.len(), |shape| shape.len().saturating_sub(2));
    if spatial == 0 {
        return Err(invalid(
            "at least one spatial axis is required; supply batched [N, C, spatial...] input, [M, C/groups, kernel...] weight and one stride per spatial axis",
        ));
    }
    for (name, shape) in [("input", x), ("weight", w)] {
        if let Some(shape) = shape
            && shape.len() != spatial + 2
        {
            return Err(invalid(format!(
                "{name} rank {} does not match rank {} for {spatial} spatial axes; supply batched [N, C, spatial...] input and [M, C/groups, kernel...] weight",
                shape.len(),
                spatial + 2
            )));
        }
    }
    for (name, values, min) in [
        ("strides", g.strides, 1),
        ("dilations", g.dilations, 1),
        ("pads_begin", g.pads_begin, 0),
        ("pads_end", g.pads_end, 0),
    ] {
        if values.len() != spatial || values.iter().any(|&value| value < min) {
            return Err(invalid(format!(
                "{name} must have {spatial} entries >= {min}, one per spatial axis; got {values:?}"
            )));
        }
    }
    if g.groups <= 0 {
        return Err(invalid(format!(
            "groups must be positive; got {}",
            g.groups
        )));
    }
    let (c, m, per_group) = (
        x.and_then(|shape| shape[1].as_const()),
        w.and_then(|shape| shape[0].as_const()),
        w.and_then(|shape| shape[1].as_const()),
    );
    if c.is_some_and(|c| c % g.groups != 0)
        || m.is_some_and(|m| m % g.groups != 0)
        || per_group.is_some_and(|n| {
            n.checked_mul(g.groups)
                .is_none_or(|total| c.is_some_and(|c| c != total))
        })
    {
        return Err(invalid(format!(
            "input channels {c:?}, output channels {m:?}, and weight channels per group {per_group:?} are incompatible with groups={}; use C = weight channels per group * groups and M divisible by groups",
            g.groups
        )));
    }
    if let Some(bias) = bias
        && (bias.len() != 1 || matches!((bias[0].as_const(), m), (Some(b), Some(m)) if b != m))
    {
        return Err(invalid(format!(
            "bias shape {} must be [M], one entry per output channel (M={m:?})",
            super::describe_shape(bias)
        )));
    }
    for axis in 0..spatial {
        if let Some(k) = w.and_then(|shape| shape[axis + 2].as_const())
            && (k <= 0
                || (k - 1)
                    .checked_mul(g.dilations[axis])
                    .and_then(|n| n.checked_add(1))
                    .is_none())
        {
            return Err(invalid(format!(
                "kernel extent {k} and dilation {} at spatial axis {axis} must produce a positive effective kernel that fits in int64",
                g.dilations[axis]
            )));
        }
        let dim = x.and_then(|shape| shape[axis + 2].as_const());
        let (begin, end) = (g.pads_begin[axis], g.pads_end[axis]);
        if dim
            .unwrap_or(0)
            .checked_add(begin)
            .and_then(|n| n.checked_add(end))
            .is_none()
        {
            return Err(invalid(format!(
                "padding ({begin}, {end}) at spatial axis {axis} overflows int64 with input extent {dim:?}; reduce the padding or input extent"
            )));
        }
    }
    Ok(())
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("forward Conv: {detail}"))
}

impl ConvOps for OpBuilder<'_> {
    type Value = Value;

    fn conv_shape(&self, value: &Value) -> Result<Option<Cow<'_, [DimExpr]>>> {
        Ok(self
            .type_info(value)?
            .map(|info| Cow::Borrowed(info.shape.as_slice())))
    }

    fn emit_conv(
        &mut self,
        input: &Value,
        weight: &Value,
        bias: Option<&Value>,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        match bias {
            Some(bias) => self.op(
                operator,
                &[input.into(), weight.into(), bias.into()],
                attributes,
            ),
            None => self.op(operator, &[input.into(), weight.into()], attributes),
        }
    }
}
