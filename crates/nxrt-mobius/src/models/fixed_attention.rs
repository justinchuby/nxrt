//! Contiguous absolute positions with fixed-capacity head-major storage.
use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
    nn::ProjectionValues,
    state::{IndexedKvRead, KvCache},
};
use nxrt_ir::{Attribute, state::KvAttentionOptions};

#[derive(Clone)]
pub(super) struct Positions {
    write_start: Value,
    valid_lengths: Value,
}
impl Positions {
    pub fn new(op: &mut OpBuilder<'_>, positions: &Value) -> Result<Self> {
        // The linear scatter writes U consecutive rows from start. The last
        // query aligns with start + U - 1 regardless of allocation capacity.
        let write_start = op.onnx(
            "Gather",
            &[positions.into(), Input::I64(0)],
            &[("axis", Attribute::Int(1))],
        )?;
        let count = op.onnx(
            "Shape",
            &[positions.into()],
            &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
        )?;
        let valid_lengths = op.add(&write_start, &count)?;
        Ok(Self {
            write_start,
            valid_lengths,
        })
    }
}

pub(super) struct CausalReader {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub value_width: usize,
    pub left: Option<i64>,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
}
impl CausalReader {
    pub fn forward_state(
        &self,
        op: &mut OpBuilder<'_>,
        p: ProjectionValues,
        positions: &Positions,
        cache: &KvCache,
        padding: Option<&Value>,
    ) -> Result<(Value, KvCache)> {
        let (query, scale) = op.attention_scale(p.query, self.scale)?;
        let mut split = |v: &Value, heads: usize, width: usize| -> Result<Value> {
            let v = op.reshape_to(v, &[0, 0, heads as i64, width as i64])?;
            op.transpose(&v, &[0, 2, 1, 3])
        };
        let q = split(&query, self.heads, self.head_width)?;
        let k = split(&p.key, self.kv_heads, self.head_width)?;
        let v = split(&p.value, self.kv_heads, self.value_width)?;
        let next = op.kv_indexed_update(cache, &k, &v, &positions.write_start)?;
        let context = op.kv_indexed_attention(
            &q,
            &next,
            IndexedKvRead::Prefix {
                valid_lengths: &positions.valid_lengths,
                options: KvAttentionOptions {
                    scale,
                    softcap: self.softcap,
                    visibility: nxrt_ir::state::KvVisibility {
                        causal: true,
                        left: self.left,
                        right: None,
                    },
                },
            },
            padding,
        )?;
        let ctx = op.transpose(&context, &[0, 2, 1, 3])?;
        Ok((op.reshape_to(&ctx, &[0, 0, -1])?, next))
    }
}
