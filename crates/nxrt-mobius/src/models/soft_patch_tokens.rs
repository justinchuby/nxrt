//! Turn contiguous groups of patch rows into soft vocabulary tokens.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::{LayerNorm, Linear},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct SoftPatchTokens {
    pub hidden: NonZeroUsize,
    pub group: NonZeroUsize,
    pub reserved: NonZeroUsize,
    pub projection: Linear,
    pub scale: Parameter,
    pub bias: Parameter,
    pub epsilon: f32,
    pub dtype: DataType,
}

impl SoftPatchTokens {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let x = graph.input(
            "pre_norm_hidden_states",
            self.dtype,
            vec![rows, self.hidden.get().into()],
        )?;
        let tokens = self.forward(&mut graph.ops(), &x)?;
        graph.output("visual_tokens", &tokens)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let hidden = self.hidden.get();
        let wide = hidden
            .checked_mul(self.group.get())
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("soft patch token group width exceeds Int64"))?;
        let active = self.projection.output_width();
        let reserved = i64::try_from(self.reserved.get())
            .map_err(|_| invalid("reserved soft-token vocabulary width exceeds Int64"))?;
        if self.projection.input_width() != wide as usize
            || self.scale.binding().logical_shape != [active]
            || active
                .checked_add(self.reserved.get())
                .is_none_or(|n| i64::try_from(n).is_err())
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid(
                "soft patch tokenizer requires matching group and vocabulary geometry and Float32 or BFloat16 states",
            ));
        }
        let norm = LayerNorm::new(
            self.scale.clone(),
            Some(self.bias.clone()),
            self.epsilon,
            DataType::Float32,
        )?;
        let x = op.cast(x, DataType::Float32)?;
        let x = op.reshape_to(&x, &[-1, wide])?;
        let x = self.projection.forward(op, x)?;
        let x = round_source(op, x, self.dtype)?;
        let x = norm.forward(op, x)?;
        let x = round_source(op, x, self.dtype)?;
        let x = op.onnx("Softmax", &[(&x).into()], &[("axis", Attribute::Int(-1))])?;
        let x = op.cast(&x, self.dtype)?;
        op.onnx(
            "Pad",
            &[(&x).into(), Input::Ints(&[0, 0, 0, reserved])],
            &[],
        )
    }
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(message.into())
}
