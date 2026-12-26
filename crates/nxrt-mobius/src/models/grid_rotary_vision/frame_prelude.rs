//! Insert a learned class row and its rotary factors into packed frames.

use super::{F32, gather, invalid, unsqueeze};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{LayerNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct PackedFramePrelude {
    pub class_token: Parameter,
    pub class_angles: Parameter,
    pub scale: Parameter,
    pub bias: Parameter,
    pub epsilon: f32,
    pub dtype: DataType,
    pub width: usize,
    pub half_head: usize,
}

impl PackedFramePrelude {
    /// Pack frames in source order. The supplied map has one zero per frame
    /// followed by one-based indices into that frame's original patch rows.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if self.width == 0
            || self.half_head == 0
            || self.class_token.binding().logical_shape != [self.width]
            || self.class_angles.binding().logical_shape != [1, self.half_head]
            || self.scale.binding().logical_shape != [self.width]
            || !matches!(self.dtype, F32 | DataType::BFloat16)
        {
            return Err(invalid(
                "packed frame prelude needs compatible class, rotary and normalization dimensions and Float32 or BFloat16 states",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let patches = graph.symbol("packed_patches")?;
        let rows = graph.symbol("patches_with_class")?;
        let hidden = graph.input(
            "patch_hidden_states",
            self.dtype,
            vec![patches, self.width.into()],
        )?;
        let cos = graph.input(
            "patch_rotary_cos",
            F32,
            vec![patches, self.half_head.into()],
        )?;
        let sin = graph.input(
            "patch_rotary_sin",
            F32,
            vec![patches, self.half_head.into()],
        )?;
        let order = graph.input("frame_pack", DataType::Int64, vec![rows])?;
        let (hidden, cos, sin) = self.forward(&mut graph.ops(), hidden, cos, sin, &order)?;
        graph.output("hidden_states", &hidden)?;
        graph.output("rotary_cos", &cos)?;
        graph.output("rotary_sin", &sin)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        cos: Value,
        sin: Value,
        order: &Value,
    ) -> Result<(Value, Value, Value)> {
        let insert = |op: &mut OpBuilder<'_>, class: &Value, patches: &Value| {
            let table = op.onnx(
                "Concat",
                &[class.into(), patches.into()],
                &[("axis", Attribute::Int(0))],
            )?;
            gather(op, &table, order.into(), 0)
        };
        let class = read_parameter(op, &self.class_token, self.dtype)?;
        let class = unsqueeze(op, &class, &[0])?;
        let hidden = insert(op, &class, &hidden)?;
        let hidden = op.cast(&hidden, F32)?;
        let norm = LayerNorm::new(
            self.scale.clone(),
            Some(self.bias.clone()),
            self.epsilon,
            F32,
        )?;
        let hidden = norm.forward(op, hidden)?;
        let hidden = op.cast(&hidden, self.dtype)?;
        let angles = read_parameter(op, &self.class_angles, F32)?;
        let class_cos = op.unary("Cos", &angles)?;
        let class_sin = op.unary("Sin", &angles)?;
        Ok((
            hidden,
            insert(op, &class_cos, &cos)?,
            insert(op, &class_sin, &sin)?,
        ))
    }
}
