//! Grouped causal attention with eager checkpoint-precision boundaries.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::ComponentArtifact,
    models::grid_rotary_vision::round_source,
    nn::{SlidingWindowMask, WindowInputs},
    state::{KvCache, KvSpec},
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

pub struct RoundedCausalAttention {
    pub heads: NonZeroUsize,
    pub kv_heads: NonZeroUsize,
    pub width: NonZeroUsize,
    pub dtype: DataType,
    pub context_limit: NonZeroUsize,
    pub window: Option<NonZeroUsize>,
}

impl RoundedCausalAttention {
    /// Q/K/V use BSNH layout. Feedback uses the generic Float32 append KV ABI,
    /// carrying the exact checkpoint-representable key and value numbers.
    pub fn build(&self, layer: usize, limits: Limits) -> Result<ComponentArtifact> {
        if !self.heads.get().is_multiple_of(self.kv_heads.get())
            || self
                .heads
                .get()
                .checked_mul(self.width.get())
                .is_none_or(|n| i64::try_from(n).is_err())
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(MobiusError::InvalidArgument(
                "rounded causal attention requires compatible grouped heads and Float32 or BFloat16 inputs".into(),
            ));
        }
        let mut g = GraphBuilder::new(limits);
        let batch = g.symbol("batch")?;
        let tokens = g.symbol("tokens")?;
        let past = g.symbol("past_tokens")?;
        let q = g.input(
            "query",
            self.dtype,
            vec![
                batch,
                tokens,
                self.heads.get().into(),
                self.width.get().into(),
            ],
        )?;
        let kv_shape = vec![
            batch,
            tokens,
            self.kv_heads.get().into(),
            self.width.get().into(),
        ];
        let k = g.input("key", self.dtype, kv_shape.clone())?;
        let v = g.input("value", self.dtype, kv_shape)?;
        let state = g.kv_input(
            "attention_kv",
            layer,
            KvSpec {
                batch,
                heads: self.kv_heads,
                key_width: self.width,
                value_width: self.width,
                capacity: self.context_limit,
            },
            past,
        )?;
        let (out, next) = self.forward(&mut g.ops(), [q, k, v], &state)?;
        g.output("attention_context", &out)?;
        g.kv_output(&state, &next)?;
        g.finish_component()
    }

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        past: &KvCache,
    ) -> Result<(Value, KvCache)> {
        let mut head_major = |x: Value| {
            let x = op.cast(&x, DataType::Float32)?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = head_major(q)?;
        let k = head_major(k)?;
        let v = head_major(v)?;
        let next = op.kv_append(past, &k, &v)?;
        let keep = SlidingWindowMask::new(self.window.unwrap_or(self.context_limit).get())?
            .forward(
                op,
                WindowInputs {
                    query: q.clone(),
                    past_key: past.operands()[0].clone(),
                },
            )?;
        let [k, v] = next.operands();
        let heads = self.heads.get() as i64;
        let (k, v) = if self.heads == self.kv_heads {
            (k.clone(), v.clone())
        } else {
            let ids = op.onnx("Range", &[0i64.into(), heads.into(), 1i64.into()], &[])?;
            let group = (self.heads.get() / self.kv_heads.get()) as i64;
            let ids = op.onnx("Div", &[(&ids).into(), group.into()], &[])?;
            let mut gather = |x: &Value| {
                op.onnx(
                    "Gather",
                    &[x.into(), (&ids).into()],
                    &[("axis", Attribute::Int(1))],
                )
            };
            (gather(k)?, gather(v)?)
        };
        let k = op.transpose(&k, &[0, 1, 3, 2])?;
        let scores = op.matmul(&q, &k)?;
        let scores = round_source(op, scores, self.dtype)?;
        let scale = (self.width.get() as f64).sqrt().recip() as f32;
        let scores = op.onnx("Mul", &[(&scores).into(), scale.into()], &[])?;
        let scores = round_source(op, scores, self.dtype)?;
        let scores = op.onnx(
            "Where",
            &[
                (&keep).into(),
                (&scores).into(),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        let prob = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let prob = round_source(op, prob, self.dtype)?;
        let out = op.matmul(&prob, &v)?;
        let out = op.transpose(&out, &[0, 2, 1, 3])?;
        let out = op.reshape_to(&out, &[0, 0, heads * self.width.get() as i64])?;
        Ok((op.cast(&out, self.dtype)?, next))
    }
}
