//! Contiguous absolute positions with fixed-capacity head-major storage.
use super::dense::KvValues;
use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
    nn::ProjectionValues,
    state::{KvCache, indexed_component, read_components},
};

pub(super) struct Positions {
    pub write_start: Value,
    pub cache_pos: Value,
    pub q_pos: Value,
    pub causal_mask: Value,
}
impl Positions {
    pub fn new(op: &mut OpBuilder<'_>, positions: &Value, context: usize) -> Result<Self> {
        let write_start = op.onnx(
            "Gather",
            &[positions.into(), Input::I64(0)],
            &[("axis", nxrt_ir::Attribute::Int(1))],
        )?;
        let cache_pos = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(context as i64), Input::I64(1)],
            &[],
        )?;
        let q_pos = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        let causal_mask = op.onnx("LessOrEqual", &[(&cache_pos).into(), (&q_pos).into()], &[])?;

        Ok(Self {
            write_start,
            cache_pos,
            q_pos,
            causal_mask,
        })
    }
}

pub(super) struct Geometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
}
impl Geometry {
    fn project(&self, op: &mut OpBuilder<'_>, p: ProjectionValues) -> Result<[Value; 3]> {
        let to_4d = |op: &mut OpBuilder<'_>, v: Value, heads: usize| -> Result<Value> {
            let v = op.reshape_to(&v, &[0, 0, heads as i64, self.head_width as i64])?;
            op.transpose(&v, &[0, 2, 1, 3])
        };
        Ok([
            to_4d(op, p.query, self.heads)?,
            to_4d(op, p.key, self.kv_heads)?,
            to_4d(op, p.value, self.kv_heads)?,
        ])
    }

    fn flatten_context(op: &mut OpBuilder<'_>, context: &Value) -> Result<Value> {
        let ctx = op.transpose(context, &[0, 2, 1, 3])?;
        op.reshape_to(&ctx, &[0, 0, -1])
    }

    pub fn forward_state(
        &self,
        op: &mut OpBuilder<'_>,
        p: ProjectionValues,
        write_start: &Value,
        fixed_mask: &Value,
        cache: &KvCache,
    ) -> Result<(Value, KvCache)> {
        let [q, k, v] = self.project(op, p)?;
        let next = op.kv_indexed_update(cache, &k, &v, write_start)?;
        let context = op.kv_masked_attention(&q, &next, Some(fixed_mask))?;
        Ok((Self::flatten_context(op, &context)?, next))
    }

    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        p: ProjectionValues,
        write_start: &Value,
        fixed_mask: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let [q, k, v] = self.project(op, p)?;
        let present_key = indexed_component(op, &cache.key, &k, write_start)?;
        let present_value = indexed_component(op, &cache.value, &v, write_start)?;
        let context = read_components(op, &q, &present_key, &present_value, Some(fixed_mask))?;
        let ctx = Self::flatten_context(op, &context)?;
        Ok((
            ctx,
            KvValues {
                key: present_key,
                value: present_value,
            },
        ))
    }
}
