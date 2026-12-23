use super::{EncoderActivation, NonCausalEncoder, NormSpec, bad};
use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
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
        let shape = &weight.binding().logical_shape;
        let hidden = self.def.hidden;
        let &[out, input, kernel] = shape.as_slice() else {
            return Err(bad(format!(
                "first-layer convolution {:?} needs original [output, input/group, kernel] storage, got {shape:?}",
                conv.weight
            )));
        };
        if conv.groups == 0
            || !hidden.is_multiple_of(conv.groups)
            || input != hidden / conv.groups
            || out != hidden
            || kernel == 0
            || kernel.is_multiple_of(2)
            || i64::try_from(kernel).is_err()
            || i64::try_from(conv.groups).is_err()
            || bias.binding().logical_shape != [hidden]
        {
            return Err(bad(format!(
                "first-layer convolution {:?} shape {shape:?}, bias {:?}, groups {} cannot preserve {hidden} channels and sequence length; restore the original odd-kernel projection",
                conv.weight,
                bias.binding().logical_shape,
                conv.groups
            )));
        }
        let weight = read_parameter(op, &weight, DataType::Float32)?;
        let bias = read_parameter(op, &bias, DataType::Float32)?;
        let x = op.transpose(embeddings, &[0, 2, 1])?;
        let x = op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[
                ("pads", Attribute::Ints(vec![(kernel / 2) as i64; 2])),
                ("group", Attribute::Int(conv.groups as i64)),
            ],
        )?;
        let mut x = op.transpose(&x, &[0, 2, 1])?;
        if let Some(mask) = mask {
            let keep = op.onnx("Equal", &[mask.into(), Input::I64(1)], &[])?;
            let keep = op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[-1])], &[])?;
            x = op.onnx("Where", &[(&keep).into(), (&x).into(), Input::F32(0.)], &[])?;
        }
        let branch = conv.activation.forward(op, x)?;
        let residual = op.add(first_output, &branch)?;
        let x = self.apply_norm(op, &conv.norm, residual)?;
        if let Some(mask) = mask {
            let mask = op.cast(mask, DataType::Float32)?;
            let mask = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[-1])], &[])?;
            op.mul(&x, &mask)
        } else {
            Ok(x)
        }
    }
}
