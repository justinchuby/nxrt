//! Explicit tensor-state modules. Tasks own state IO and transaction boundaries.
use super::{compute_dtype, invalid, read_parameter};
use crate::{
    Result,
    builder::{GraphBuilder, Module, OpBuilder, Parameter, Value},
    state::{ConvHistory, ConvHistorySpec, StateNames, emit_causal_conv, history_width},
};
use nxrt_ir::{DataType, Dim};
use std::num::NonZeroUsize;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortConvActivation {
    None,
    Silu,
}
/// Depthwise causal convolution over channels-first [B,C,T].
/// Original squeezed [C,K] and ordinary [C,1,K] parameter geometry are explicit;
/// the former uses a graph Reshape, never a repacked source buffer.
#[derive(Clone)]
pub struct CausalDepthwiseConv {
    weight: Parameter,
    bias: Option<Parameter>,
    channels: usize,
    kernel: usize,
    dilation: NonZeroUsize,
    history: usize,
    dtype: DataType,
    activation: ShortConvActivation,
}
pub struct ShortConvInputs {
    pub input: Value,
    pub past: Option<Value>,
}
pub struct ShortConvOutputs {
    pub output: Value,
    pub present: Value,
}
impl CausalDepthwiseConv {
    pub fn new(
        weight: Parameter,
        bias: Option<Parameter>,
        dtype: DataType,
        activation: ShortConvActivation,
        dilation: usize,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        weight.validate_geometry()?;
        let (channels, kernel) = match weight.binding().logical_shape.as_slice() {
            [c, k] | [c, 1, k] if *c > 0 && *k > 0 => (*c, *k),
            _ => {
                return Err(invalid(
                    "causal depthwise weight must have actual positive [C,K] or [C,1,K] geometry",
                ));
            }
        };
        let history = history_width(kernel, dilation)?;
        let dilation = NonZeroUsize::new(dilation)
            .ok_or_else(|| invalid("short-convolution dilation must be positive"))?;
        if i64::try_from(channels).is_err() || i64::try_from(kernel).is_err() {
            return Err(invalid("short-convolution dimensions exceed INT64"));
        }
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
            if bias.binding().logical_shape != [channels] {
                return Err(invalid(
                    "short-convolution bias must match actual channel width",
                ));
            }
        }
        Ok(Self {
            weight,
            bias,
            channels,
            kernel,
            dilation,
            history,
            dtype,
            activation,
        })
    }
    /// Minimal canonical raw-input history, oldest→newest, not activated output.
    pub fn history_width(&self) -> usize {
        self.history
    }

    pub fn history_input(
        &self,
        graph: &mut GraphBuilder,
        name: &str,
        batch: Dim,
    ) -> Result<ConvHistory> {
        graph.conv_history_input(name, self.history_spec(batch)?)
    }

    pub fn tensor_history_input(
        &self,
        graph: &mut GraphBuilder,
        names: StateNames<'_>,
        batch: Dim,
    ) -> Result<ConvHistory> {
        self.declare_history(graph, names, batch, None)
    }

    pub(crate) fn declare_history(
        &self,
        graph: &mut GraphBuilder,
        names: StateNames<'_>,
        batch: Dim,
        layer: Option<usize>,
    ) -> Result<ConvHistory> {
        graph.declare_conv_history(names, self.history_spec(batch)?, layer)
    }

    pub(crate) fn history_spec(&self, batch: Dim) -> Result<ConvHistorySpec> {
        Ok(ConvHistorySpec {
            batch,
            channels: NonZeroUsize::new(self.channels)
                .ok_or_else(|| invalid("short-convolution channel count must be positive"))?,
            kernel: NonZeroUsize::new(self.kernel)
                .ok_or_else(|| invalid("short-convolution kernel must be positive"))?,
            dilation: self.dilation,
            dtype: self.dtype,
        })
    }

    pub fn forward_with_history(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        history: &ConvHistory,
    ) -> Result<(Value, ConvHistory)> {
        self.forward_with_prefix_history(op, input, history, None)
    }

    pub(crate) fn forward_with_prefix_history(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        history: &ConvHistory,
        prefix_history_indices: Option<&Value>,
    ) -> Result<(Value, ConvHistory)> {
        self.check_dtype(op, input)?;
        self.check_history(op, history)?;
        let (weight, bias) = self.parameters(op)?;
        op.causal_conv_with_prefix(
            input,
            history,
            &weight,
            bias.as_ref(),
            self.activation,
            prefix_history_indices,
        )
    }

    pub(crate) fn check_history(&self, op: &OpBuilder<'_>, history: &ConvHistory) -> Result<()> {
        history.check_consumer(op, self.channels, self.kernel, self.dilation, self.dtype)
    }

    fn check_dtype(&self, op: &OpBuilder<'_>, value: &Value) -> Result<()> {
        if let Some(ty) = op.type_info(value)?
            && ty.dtype != self.dtype
        {
            return Err(invalid(format!(
                "short-convolution input/history needs explicit {:?} dtype, got {:?}; cast deliberately before calling the module",
                self.dtype, ty.dtype
            )));
        }
        Ok(())
    }

    fn parameters(&self, op: &mut OpBuilder<'_>) -> Result<(Value, Option<Value>)> {
        let mut weight = read_parameter(op, &self.weight, self.dtype)?;
        if self.weight.binding().logical_shape.len() == 2 {
            // The source matrix fixes both channels and kernel width.
            weight = op.memo_value(&weight, b"causal.depthwise.filter".to_vec(), |op| {
                op.reshape_to(&weight, &[self.channels as i64, 1, self.kernel as i64])
            })?;
        }
        let bias = self
            .bias
            .as_ref()
            .map(|p| read_parameter(op, p, self.dtype))
            .transpose()?;
        Ok((weight, bias))
    }
}
impl Module for CausalDepthwiseConv {
    type Inputs = ShortConvInputs;
    type Outputs = ShortConvOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: ShortConvInputs) -> Result<ShortConvOutputs> {
        for value in std::iter::once(&input.input).chain(input.past.as_ref()) {
            self.check_dtype(op, value)?;
        }
        let (weight, bias) = self.parameters(op)?;
        let (output, present) = emit_causal_conv(
            op,
            &input.input,
            &weight,
            bias.as_ref(),
            input.past.as_ref(),
            self.dilation.get() as i64,
            self.activation,
        )?;
        Ok(ShortConvOutputs { output, present })
    }
}
