//! Mask-aware GLU, depthwise convolution and BatchNorm for Conformer blocks.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    models::grid_rotary_vision::round_source,
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct AffineConv1d {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

pub struct ConformerConvolution {
    pub expand: AffineConv1d,
    pub depthwise: AffineConv1d,
    pub project: AffineConv1d,
    /// BatchNorm scale, bias, mean and variance in ONNX order.
    pub normalization: [Parameter; 4],
    pub activation: Activation,
    pub dtype: DataType,
}

pub struct ConformerConvolutionInputs {
    pub hidden: Value,
    pub mask: Value,
}

impl ConformerConvolution {
    fn geometry(&self) -> Result<(usize, i64)> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "Conformer convolution requires a doubled pointwise GLU projection, an odd depthwise kernel, and matching BatchNorm and output widths".into()
        )
        };
        let [width, 1, kernel] = *self.depthwise.weight.binding().logical_shape.as_slice() else {
            return Err(invalid());
        };
        let doubled = width
            .checked_mul(2)
            .filter(|&w| i64::try_from(w).is_ok())
            .ok_or_else(invalid)?;
        let has_geometry = |conv: &AffineConv1d, shape: [usize; 3]| {
            conv.weight.binding().logical_shape == shape
                && conv
                    .bias
                    .as_ref()
                    .is_none_or(|b| b.binding().logical_shape == [shape[0]])
        };
        if width == 0
            || kernel % 2 != 1
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !has_geometry(&self.expand, [doubled, width, 1])
            || !has_geometry(&self.depthwise, [width, 1, kernel])
            || !has_geometry(&self.project, [width, width, 1])
            || self
                .normalization
                .iter()
                .any(|p| p.binding().logical_shape != [width])
        {
            return Err(invalid());
        }
        Ok((width, i64::try_from(kernel).map_err(|_| invalid())?))
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (width, _) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let hidden = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, frames, width.into()],
        )?;
        let mask = graph.input("attention_mask", DataType::Bool, vec![batch, frames])?;
        let y = self.forward(
            &mut graph.ops(),
            ConformerConvolutionInputs { hidden, mask },
        )?;
        graph.output("convolution_output", &y)?;
        graph.finish()
    }
}

impl Module for ConformerConvolution {
    type Inputs = ConformerConvolutionInputs;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Value> {
        let (width, kernel) = self.geometry()?;
        let x = op.type_info(&input.hidden)?;
        let m = op.type_info(&input.mask)?;
        if !x.zip(m).is_some_and(|(x, m)| {
            x.rank() == 3
                && x.dtype == self.dtype
                && x.shape[2].as_const() == Some(width as i64)
                && m.dtype == DataType::Bool
                && m.shape == x.shape[..2]
        }) {
            return Err(MobiusError::InvalidArgument(format!(
                "Conformer convolution needs {:?} hidden rows [batch, frames, {width}] and a matching Boolean mask [batch, frames]",
                self.dtype
            )));
        }
        let round = |op: &mut OpBuilder<'_>, x| round_source(op, x, self.dtype);
        let apply = |op: &mut OpBuilder<'_>, x: &Value, layer: &AffineConv1d, pad, groups| {
            let w = read_parameter(op, &layer.weight, DataType::Float32)?;
            let b = layer
                .bias
                .as_ref()
                .map(|p| read_parameter(op, p, DataType::Float32))
                .transpose()?;
            let y = conv(
                op,
                x,
                &w,
                b.as_ref(),
                ConvGeometry {
                    strides: &[1],
                    dilations: &[1],
                    pads_begin: &[pad],
                    pads_end: &[pad],
                    groups,
                },
            )?;
            round(op, y)
        };
        let x = op.cast(&input.hidden, DataType::Float32)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = apply(op, &x, &self.expand, 0, 1)?;
        let split = |op: &mut OpBuilder<'_>, start, end| {
            op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[1]),
                ],
                &[],
            )
        };
        let width = width as i64;
        let left = split(op, 0, width)?;
        let right = split(op, width, 2 * width)?;
        let right = op.unary("Sigmoid", &right)?;
        let x = op.mul(&left, &right)?;
        let x = round(op, x)?;
        let mask = op.onnx("Unsqueeze", &[(&input.mask).into(), Input::Ints(&[1])], &[])?;
        let x = op.onnx("Where", &[(&mask).into(), (&x).into(), Input::F32(0.)], &[])?;
        let x = apply(op, &x, &self.depthwise, (kernel - 1) / 2, width)?;
        let mut args = vec![x];
        for p in &self.normalization {
            args.push(read_parameter(op, p, DataType::Float32)?);
        }
        let x = op.onnx(
            "BatchNormalization",
            &args.iter().map(Input::Value).collect::<Vec<_>>(),
            &[("epsilon", Attribute::Float(1e-5))],
        )?;
        let x = round(op, x)?;
        let x = self.activation.forward(op, x)?;
        let x = round(op, x)?;
        let x = apply(op, &x, &self.project, 0, 1)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        op.cast(&x, self.dtype)
    }
}
