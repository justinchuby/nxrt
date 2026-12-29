use super::{EncoderActivation, NonCausalEncoder, NormSpec, bad};
use crate::{
    Result,
    builder::{Input, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

#[derive(Clone, Debug)]
pub struct FirstLayerConvolution {
    pub weight: String,
    pub bias: String,
    pub groups: usize,
    pub activation: EncoderActivation,
    pub norm: NormSpec,
}

pub(crate) struct FirstLayerConvParameters<'a> {
    pub weight: &'a Parameter,
    pub bias: &'a Parameter,
    pub hidden: usize,
    pub groups: usize,
    pub activation: EncoderActivation,
}

impl NonCausalEncoder {
    pub(super) fn convolve_first_layer(
        &self,
        op: &mut OpBuilder<'_>,
        conv: &FirstLayerConvolution,
        embeddings: &Value,
        first_output: &Value,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let weight = self.param(&conv.weight)?;
        let bias = self.param(&conv.bias)?;
        apply_first_layer_convolution(
            op,
            FirstLayerConvParameters {
                weight: &weight,
                bias: &bias,
                hidden: self.def.hidden,
                groups: conv.groups,
                activation: conv.activation,
            },
            embeddings,
            first_output,
            mask,
            |op, residual| self.apply_norm(op, &conv.norm, residual),
        )
    }
}

pub(crate) fn apply_first_layer_convolution(
    op: &mut OpBuilder<'_>,
    parameters: FirstLayerConvParameters<'_>,
    embeddings: &Value,
    first_output: &Value,
    mask: Option<&Value>,
    normalize: impl FnOnce(&mut OpBuilder<'_>, Value) -> Result<Value>,
) -> Result<Value> {
    let FirstLayerConvParameters {
        weight,
        bias,
        hidden,
        groups,
        activation,
    } = parameters;
    let name = &weight.binding().name;
    let shape = &weight.binding().logical_shape;
    let bias_shape = &bias.binding().logical_shape;
    let &[out, input, kernel] = shape.as_slice() else {
        return Err(bad(format!(
            "first-layer convolution {name:?} needs original [output, input/group, kernel] storage, got {shape:?}"
        )));
    };
    if groups == 0
        || !hidden.is_multiple_of(groups)
        || input != hidden / groups
        || out != hidden
        || kernel == 0
        || kernel.is_multiple_of(2)
        || i64::try_from(kernel).is_err()
        || i64::try_from(groups).is_err()
        || bias_shape.as_slice() != [hidden]
    {
        return Err(bad(format!(
            "first-layer convolution {name:?} shape {shape:?}, bias {bias_shape:?}, groups {groups} cannot preserve {hidden} channels and sequence length; restore the original odd-kernel projection"
        )));
    }
    let weight = read_parameter(op, weight, DataType::Float32)?;
    let bias = read_parameter(op, bias, DataType::Float32)?;
    let x = op.transpose(embeddings, &[0, 2, 1])?;
    let x = op.onnx(
        "Conv",
        &[(&x).into(), (&weight).into(), (&bias).into()],
        &[
            ("pads", Attribute::Ints(vec![(kernel / 2) as i64; 2])),
            ("group", Attribute::Int(groups as i64)),
        ],
    )?;
    let mut x = op.transpose(&x, &[0, 2, 1])?;
    if let Some(mask) = mask {
        let keep = if op
            .type_info(mask)?
            .is_some_and(|ty| ty.dtype == DataType::Bool)
        {
            mask.clone()
        } else {
            op.onnx("Equal", &[mask.into(), Input::I64(1)], &[])?
        };
        let keep = op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[-1])], &[])?;
        x = op.onnx("Where", &[(&keep).into(), (&x).into(), Input::F32(0.)], &[])?;
    }
    let branch = activation.forward(op, x)?;
    let residual = op.add(first_output, &branch)?;
    let x = normalize(op, residual)?;
    if let Some(mask) = mask {
        let mask = row_weights(op, mask)?;
        op.mul(&x, &mask)
    } else {
        Ok(x)
    }
}

pub(super) fn row_weights(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"encoder/row_weights".to_vec(), |op| {
        let mask = op.cast(mask, DataType::Float32)?;
        op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[-1])], &[])
    })
}
