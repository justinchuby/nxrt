//! Grouped causal attention with eager checkpoint-precision boundaries.
use super::{
    clipped_swiglu::ClippedSwiGlu,
    head_gated_readout::HeadGatedReadout,
    normalized_qkv::{NormalizedQkv, SplitRotary},
    ordered_experts::OrderedExperts,
    rms_lm_readout::RmsLmReadout,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    models::grid_rotary_vision::round_source,
    nn::{CorrectedSigmoidRouter, RmsNorm, SlidingWindowMask, WindowInputs},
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

pub struct OffsetRmsBlock {
    pub attention_norm: Parameter,
    pub ffn_norm: Parameter,
    pub epsilon: f32,
    pub scale_offset: f32,
    pub ffn: OffsetRmsFfn,
}

pub enum OffsetRmsFfn {
    Dense(ClippedSwiGlu),
    Routed(Box<RoutedFfn>),
}

pub struct RoutedFfn {
    pub shared: ClippedSwiGlu,
    pub router: CorrectedSigmoidRouter,
    pub experts: OrderedExperts,
}

pub struct RoundedDecoderLayer {
    pub attention: RoundedCausalAttention,
    pub qkv: NormalizedQkv,
    pub rotary: SplitRotary,
    pub readout: HeadGatedReadout,
    pub block: OffsetRmsBlock,
}

/// Run a sequence of original decoder layers over caller-assembled embeddings.
pub fn build_rounded_decoder(
    layers: &[RoundedDecoderLayer],
    output: &RmsLmReadout,
    limits: Limits,
) -> Result<ComponentArtifact> {
    if layers.is_empty()
        || layers
            .iter()
            .any(|l| l.qkv.input_width() != output.hidden() || l.attention.dtype != output.dtype())
    {
        return Err(MobiusError::InvalidArgument(
            "rounded decoder needs nonempty layers with common readout width and precision".into(),
        ));
    }
    let mut g = GraphBuilder::new(limits);
    let batch = g.symbol("batch")?;
    let tokens = g.symbol("tokens")?;
    let past = g.symbol("past_tokens")?;
    let input = g.input(
        "inputs_embeds",
        DataType::Float32,
        vec![batch, tokens, output.hidden().into()],
    )?;
    let positions = g.input("position_ids", DataType::Int64, vec![batch, tokens])?;
    let caches = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            l.attention
                .declare(&mut g, &format!("attention_kv.{i}"), i, batch, past)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut x = g.ops().cast(&input, output.dtype())?;
    let mut next = Vec::with_capacity(layers.len());
    for (i, (l, cache)) in layers.iter().zip(&caches).enumerate() {
        let (y, new) = g.ops().with_scope(format!("layers/{i}"), |op| {
            l.attention.projected_forward(
                op,
                (&l.qkv, &l.rotary, &l.readout),
                Some(&l.block),
                x,
                &positions,
                cache,
            )
        })?;
        x = y;
        next.push(new);
    }
    let logits = output.forward(&mut g.ops(), x)?;
    g.output("logits", &logits)?;
    for (cache, next) in caches.iter().zip(&next) {
        g.kv_output(cache, next)?;
    }
    g.finish_component()
}

impl RoundedCausalAttention {
    /// Q/K/V use BSNH layout. Feedback uses the generic Float32 append KV ABI,
    /// carrying the exact checkpoint-representable key and value numbers.
    pub(super) fn validate(&self) -> Result<()> {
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
        Ok(())
    }

    pub fn build(&self, layer: usize, limits: Limits) -> Result<ComponentArtifact> {
        self.validate()?;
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

    /// Wire projection, rotary, typed cache feedback and the gated readout in one graph.
    pub fn build_projected(
        &self,
        qkv: &NormalizedQkv,
        rotary: &SplitRotary,
        readout: &HeadGatedReadout,
        layer: usize,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        self.build_projected_graph(qkv, rotary, readout, None, layer, limits)
    }

    pub fn build_block(
        &self,
        qkv: &NormalizedQkv,
        rotary: &SplitRotary,
        readout: &HeadGatedReadout,
        block: &OffsetRmsBlock,
        layer: usize,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        self.build_projected_graph(qkv, rotary, readout, Some(block), layer, limits)
    }

    fn build_projected_graph(
        &self,
        qkv: &NormalizedQkv,
        rotary: &SplitRotary,
        readout: &HeadGatedReadout,
        block: Option<&OffsetRmsBlock>,
        layer: usize,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        let mut g = GraphBuilder::new(limits);
        let batch = g.symbol("batch")?;
        let tokens = g.symbol("tokens")?;
        let past = g.symbol("past_tokens")?;
        let hidden = g.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, qkv.input_width().into()],
        )?;
        let positions = g.input("position_ids", DataType::Int64, vec![batch, tokens])?;
        let state = self.declare(&mut g, "attention_kv", layer, batch, past)?;
        let name = if block.is_some() {
            "layer_output"
        } else {
            "attention_output"
        };
        let (out, next) = self.projected_forward(
            &mut g.ops(),
            (qkv, rotary, readout),
            block,
            hidden,
            &positions,
            &state,
        )?;
        g.output(name, &out)?;
        g.kv_output(&state, &next)?;
        g.finish_component()
    }

    pub(super) fn declare(
        &self,
        g: &mut GraphBuilder,
        name: &str,
        layer: usize,
        batch: nxrt_ir::Dim,
        past: nxrt_ir::Dim,
    ) -> Result<KvCache> {
        g.kv_input(
            name,
            layer,
            KvSpec {
                batch,
                heads: self.kv_heads,
                key_width: self.width,
                value_width: self.width,
                capacity: self.context_limit,
            },
            past,
        )
    }

    fn projected_forward(
        &self,
        op: &mut OpBuilder<'_>,
        (qkv, rotary, readout): (&NormalizedQkv, &SplitRotary, &HeadGatedReadout),
        block: Option<&OffsetRmsBlock>,
        hidden: Value,
        positions: &Value,
        state: &KvCache,
    ) -> Result<(Value, KvCache)> {
        self.validate()?;
        if !qkv.check_attention_geometry(
            self.heads.get(),
            self.kv_heads.get(),
            self.width.get(),
            self.dtype,
        ) || !readout.matches(
            qkv.input_width(),
            self.heads.get(),
            self.width.get(),
            self.dtype,
        ) || !rotary.fits(self.width.get())
        {
            return Err(MobiusError::InvalidArgument(
                "projected attention requires matching QKV, rotary, cache and head-gate geometry"
                    .into(),
            ));
        }
        let norms = block
            .as_ref()
            .map(|b| {
                let norm = |p: &Parameter| -> Result<RmsNorm> {
                    if p.binding().logical_shape != [qkv.input_width()] {
                        return Err(MobiusError::InvalidArgument(
                            "block norm scale must match the hidden width".into(),
                        ));
                    }
                    RmsNorm::new(p.clone(), b.epsilon, DataType::Float32)?
                        .with_scale_offset(b.scale_offset)
                };
                Ok::<_, MobiusError>((norm(&b.attention_norm)?, norm(&b.ffn_norm)?))
            })
            .transpose()?;
        let normalize = |op: &mut OpBuilder<'_>, norm: &RmsNorm, x: &Value| {
            let x = op.cast(x, DataType::Float32)?;
            let x = norm.forward(op, x)?;
            op.cast(&x, self.dtype)
        };
        let attention_input = if let Some((norm, _)) = &norms {
            normalize(op, norm, &hidden)?
        } else {
            hidden.clone()
        };
        let p = op.with_scope("qkv", |op| qkv.forward(op, attention_input.clone()))?;
        let p = op.with_scope("rotary", |op| rotary.forward(op, p, positions, self.dtype))?;
        let (context, next) = op.with_scope("attention", |op| {
            self.forward(op, [p.query, p.key, p.value], state)
        })?;
        let out = op.with_scope("readout", |op| {
            readout.forward(op, attention_input, context)
        })?;
        let out = if let Some((block, (_, norm))) = block.zip(norms) {
            let residual = op.add(&hidden, &out)?;
            let x = normalize(op, &norm, &residual)?;
            let out = op.with_scope("ffn", |op| match &block.ffn {
                OffsetRmsFfn::Dense(ffn) => ffn.forward(op, x),
                OffsetRmsFfn::Routed(routed) => {
                    let RoutedFfn {
                        shared,
                        router,
                        experts,
                    } = routed.as_ref();
                    let [ids, weights] = router.forward(op, x.clone())?;
                    let routed = experts.forward(op, x.clone(), ids, weights)?;
                    let shared = shared.forward(op, x)?;
                    op.add(&routed, &shared)
                }
            })?;
            op.add(&residual, &out)?
        } else {
            out
        };
        Ok((out, next))
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        qkv: [Value; 3],
        past: &KvCache,
    ) -> Result<(Value, KvCache)> {
        self.attend(op, qkv, past, false)
    }

    pub(super) fn forward_local(
        &self,
        op: &mut OpBuilder<'_>,
        qkv: [Value; 3],
        past: &KvCache,
    ) -> Result<(Value, KvCache)> {
        self.attend(op, qkv, past, true)
    }

    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        past: &KvCache,
        retain_local: bool,
    ) -> Result<(Value, KvCache)> {
        let mut head_major = |x: Value| {
            let x = op.cast(&x, DataType::Float32)?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = head_major(q)?;
        let k = head_major(k)?;
        let v = head_major(v)?;
        let window = SlidingWindowMask::new(self.window.unwrap_or(self.context_limit).get())?;
        let keep = window.forward(
            op,
            WindowInputs {
                query: q.clone(),
                past_key: past.operands()[0].clone(),
            },
        )?;
        if retain_local {
            let pending = op.kv_append_local_pending(past, &k, &v, &window)?;
            let context = self.score(op, q, pending.bank().operands(), keep)?;
            Ok((context, pending.finish(op)?))
        } else {
            let next = op.kv_append(past, &k, &v)?;
            Ok((self.score(op, q, next.operands().each_ref(), keep)?, next))
        }
    }

    pub(super) fn score(
        &self,
        op: &mut OpBuilder<'_>,
        q: Value,
        [k, v]: [&Value; 2],
        keep: Value,
    ) -> Result<Value> {
        let (k, v) = if self.heads == self.kv_heads {
            (k.clone(), v.clone())
        } else {
            let heads = self.heads.get();
            op.check_inline_budget(heads.checked_mul(8).ok_or_else(|| {
                MobiusError::InvalidArgument("head map exceeds addressable storage".into())
            })?)?;
            let group = heads / self.kv_heads;
            let ids = (0..heads).map(|i| (i / group) as i64).collect::<Vec<_>>();
            let mut gather = |x: &Value| {
                op.onnx(
                    "Gather",
                    &[x.into(), Input::Ints(&ids)],
                    &[("axis", Attribute::Int(1))],
                )
            };
            (gather(k)?, gather(v)?)
        };
        rounded_attention_context(op, [&q, &k, &v], &keep, self.heads, self.width, self.dtype)
    }
}

/// Unscaled, wide head-major Q/K/V with already matched query and KV heads.
pub(super) fn rounded_attention_context(
    op: &mut OpBuilder<'_>,
    [q, k, v]: [&Value; 3],
    keep: &Value,
    heads: NonZeroUsize,
    width: NonZeroUsize,
    dtype: DataType,
) -> Result<Value> {
    let k = op.transpose(k, &[0, 1, 3, 2])?;
    let scores = op.matmul(q, &k)?;
    let scores = round_source(op, scores, dtype)?;
    let scale = (width.get() as f64).sqrt().recip() as f32;
    let scores = op.onnx("Mul", &[(&scores).into(), scale.into()], &[])?;
    let scores = round_source(op, scores, dtype)?;
    let scores = op.onnx(
        "Where",
        &[keep.into(), (&scores).into(), Input::F32(f32::NEG_INFINITY)],
        &[],
    )?;
    let prob = op.onnx(
        "Softmax",
        &[(&scores).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let prob = round_source(op, prob, dtype)?;
    let out = op.matmul(&prob, v)?;
    let out = op.transpose(&out, &[0, 2, 1, 3])?;
    let out = op.reshape_to(&out, &[0, 0, (heads.get() * width.get()) as i64])?;
    op.cast(&out, dtype)
}
