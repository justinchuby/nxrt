// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Causal Gemma 4 text decoder supporting all upstream `llama.cpp` variants:
//! Dense (31B / 12B), MoE (26B-A4B parallel dense + routed experts with custom
//! scaled RMS router and per-expert `ffn_down_exps.scale`), and Edge (E2B / E4B
//! Per-Layer Embeddings + KV-cache sharing).
use super::{
    decoder::{AppendHistory, BuiltModel, TaskOptions, head_major_decoder_io},
    dense::{self, CausalAttentionMask, CausalAttentionOptions, Rotary},
    embedding::TokenEmbedding,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    functional::rms_norm,
    nn::{
        Activation, GatedMlp, Linear, Projection3, RmsNorm, RoutedMlp, SlidingWindowMask, Softcap,
        read_parameter,
    },
    state::{KvBank, KvCache, KvSpec},
};
use nxrt_ir::{Attribute, DataType};
use nxrt_metadata::SequenceInputKind;
use std::{collections::BTreeSet, num::NonZeroUsize};

/// The contiguous query rows that layers after the last KV-producing layer
/// still compute once `logits_indices` selects the output rows: those layers
/// feed no cache, so only rows that reach the vocabulary projection matter.
struct OutputRowBlock {
    /// `s + [0, R)` for the `R` requested rows, where `s` is the first requested
    /// row clamped so the block fits the chunk. Shaped like `logits_indices`.
    rows: Value,
    /// The requested rows relative to `s`. A row outside the block maps to an
    /// out-of-range index, which the vocabulary `Gather` rejects instead of
    /// returning another row's logits.
    logits_indices: Value,
    /// `s + R - T`: added to the shared layers' causal frontier so block row `i`
    /// attends exactly as chunk row `s + i` does.
    shift: Value,
}

/// A contiguous block keeps every shape static and the shared layers'
/// bottom-right causal alignment exact once shifted by [`OutputRowBlock::shift`].
fn output_row_block(
    op: &mut OpBuilder<'_>,
    hidden: &Value,
    indices: &Value,
) -> Result<OutputRowBlock> {
    let hidden_shape = op.shape(hidden)?;
    let tokens = op.onnx("Gather", &[(&hidden_shape).into(), Input::I64(1)], &[])?;
    let index_shape = op.shape(indices)?;
    let requested = op.onnx("Gather", &[(&index_shape).into(), Input::I64(0)], &[])?;
    let negative = op.onnx("Less", &[indices.into(), Input::I64(0)], &[])?;
    let wrapped = op.add(indices, &tokens)?;
    let absolute = op.onnx(
        "Where",
        &[(&negative).into(), (&wrapped).into(), indices.into()],
        &[],
    )?;
    let first = op.onnx(
        "ReduceMin",
        &[(&absolute).into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let last_start = op.sub(&tokens, &requested)?;
    let last_start = op.onnx("Max", &[(&last_start).into(), Input::I64(0)], &[])?;
    let start = op.onnx("Max", &[(&first).into(), Input::I64(0)], &[])?;
    let start = op.onnx("Min", &[(&start).into(), (&last_start).into()], &[])?;
    // Keep the declared row dimension even when the request length is symbolic.
    let ones = op.onnx("Expand", &[Input::I64(1), (&index_shape).into()], &[])?;
    let offsets = op.onnx(
        "CumSum",
        &[(&ones).into(), Input::I64(0)],
        &[("exclusive", Attribute::Int(1))],
    )?;
    let rows = op.add(&offsets, &start)?;
    let relative = op.sub(&absolute, &start)?;
    let before = op.onnx("Less", &[(&relative).into(), Input::I64(0)], &[])?;
    let logits_indices = op.onnx(
        "Where",
        &[(&before).into(), (&requested).into(), (&relative).into()],
        &[],
    )?;
    let end = op.add(&start, &requested)?;
    let shift = op.sub(&end, &tokens)?;
    Ok(OutputRowBlock {
        rows,
        logits_indices,
        shift,
    })
}

pub enum Gemma4KvSource {
    /// Own KV cache (`has_kv(il) == true`): fused or separate Q/K/V, where `v_proj`
    /// may be omitted (`use_alternative_attention`: reuse raw K before K-norm as V).
    Own { qkv: Gemma4Qkv, k_norm: RmsNorm },
    /// KV-shared layer (`has_kv(il) == false`): only projects Q and attends to
    /// `source_layer`'s updated `(present_k, present_v)`.
    Shared { q_proj: Linear, source_layer: usize },
}

pub enum Gemma4Qkv {
    Fused(Projection3),
    Separate {
        q: Linear,
        k: Linear,
        v: Option<Linear>,
    },
}

pub struct Gemma4Attention {
    pub kv: Gemma4KvSource,
    pub q_norm: RmsNorm,
    pub rotary: Rotary,
    pub out: Linear,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub epsilon: f32,
    pub window: Option<SlidingWindowMask>,
}

pub enum Gemma4Ffn {
    Dense {
        pre_norm: RmsNorm,
        mlp: GatedMlp,
    },
    ParallelDenseMoe {
        dense_pre_norm: RmsNorm,
        dense_mlp: GatedMlp,
        dense_post_norm: RmsNorm,
        moe_pre_norm: RmsNorm,
        router_scale: Parameter,
        moe: Box<RoutedMlp>,
        moe_post_norm: RmsNorm,
    },
}

pub struct Gemma4PleLayer {
    pub inp_gate: Linear,
    pub proj: Linear,
    pub post_norm: RmsNorm,
}

pub struct Gemma4PleModel {
    pub dim: usize,
    pub tok_embd: Parameter,
    pub model_proj: Linear,
    pub proj_norm: Parameter,
}

pub struct Gemma4Layer {
    pub attn_norm: RmsNorm,
    pub attn: Gemma4Attention,
    pub attn_post_norm: RmsNorm,
    pub ffn: Gemma4Ffn,
    pub ffn_post_norm: RmsNorm,
    pub ple: Option<Gemma4PleLayer>,
    pub out_scale: Option<Parameter>,
}

pub struct Gemma4Definition {
    pub hidden: usize,
    pub context: usize,
    pub vocab: usize,
    pub epsilon: f32,
    pub embedding: Parameter,
    pub ple: Option<Gemma4PleModel>,
    pub output_norm: RmsNorm,
    pub output: Linear,
    pub final_softcap: Option<Softcap>,
    pub layers: Vec<Gemma4Layer>,
    pub rotary_factors: Option<TensorBinding>,
    pub sources: Vec<TensorBinding>,
}

pub struct Gemma4(Gemma4Definition);

impl Gemma4 {
    pub fn new(definition: Gemma4Definition) -> Result<Self> {
        let d = &definition;
        if d.hidden == 0
            || d.context == 0
            || d.vocab == 0
            || !d.epsilon.is_finite()
            || d.epsilon <= 0.0
            || d.layers.is_empty()
            || d.embedding.binding().logical_shape != [d.vocab, d.hidden]
            || d.output.input_width() != d.hidden
            || d.output.output_width() != d.vocab
        {
            return Err(MobiusError::InvalidArgument(
                "Gemma 4 requires positive context, normalization epsilon and a nonempty trunk with matching embedding and output dimensions".into(),
            ));
        }
        d.embedding.validate_geometry()?;
        for (i, layer) in d.layers.iter().enumerate() {
            let a = &layer.attn;
            if a.kv_heads == 0
                || a.heads == 0
                || !a.heads.is_multiple_of(a.kv_heads)
                || a.head_width == 0
                || a.head_width.checked_mul(a.heads) != Some(a.out.input_width())
                || a.out.output_width() != d.hidden
                || d.ple.is_some() != layer.ple.is_some()
            {
                return Err(MobiusError::InvalidArgument(format!(
                    "Gemma 4 layer {i} has inconsistent attention or per-layer embedding dimensions; match the trunk definition"
                )));
            }
            if let Gemma4KvSource::Shared { source_layer, .. } = &a.kv
                && (*source_layer >= i
                    || !matches!(&d.layers[*source_layer].attn.kv, Gemma4KvSource::Own { .. })
                    || d.layers[*source_layer].attn.kv_heads != a.kv_heads
                    || d.layers[*source_layer].attn.head_width != a.head_width)
            {
                return Err(MobiusError::InvalidArgument(format!(
                    "Gemma 4 layer {i} shares KV from layer {source_layer}; select an earlier KV owner with matching geometry"
                )));
            }
        }
        Ok(Self(definition))
    }

    pub fn source_context(&self) -> usize {
        self.0.context
    }

    pub fn rotary_factors(&self) -> Option<&TensorBinding> {
        self.0.rotary_factors.as_ref()
    }

    /// True when the standard ONNX `attention_mask` (`Int64 [1, total_tokens]`,
    /// binary right-padded prefix) can drive fixed-capacity opset-25
    /// `Attention`: own layers via `Attention(..., attn_mask, past_k, past_v)`
    /// with `is_causal = 1` + optional `left_window_size`, and KV-shared layers
    /// via `Attention(q, k, v, None, None, None, nonpad_kv_seqlen)` driven by
    /// `ReduceSum(attention_mask, axes=[1], keepdims=0)`.
    pub fn supports_attention_mask(&self) -> bool {
        true
    }

    pub fn build_with_inputs(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        history: AppendHistory<'_>,
    ) -> Result<BuiltModel> {
        let context = task.effective_context(self.0.context);
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        if self.0.ple.is_some() && task.sequence_source != SequenceInputKind::TokenIds {
            return Err(MobiusError::InvalidArgument(
                "Gemma 4 with Per-Layer Embeddings (n_embd_per_layer > 0) requires TokenIds input"
                    .into(),
            ));
        }
        let input = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?
            }
            SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![1.into(), tokens, self.0.hidden.into()],
            )?,
        };
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let attention_mask_input = history.mask_input();
        let attention_mask = if let Some(name) = attention_mask_input {
            let total = graph.symbol("total_tokens")?;
            Some(graph.input(name, DataType::Int64, vec![1.into(), total])?)
        } else {
            None
        };
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };

        // A narrower owner cannot discard keys that a wider or global
        // reader may observe next time. Inspect the whole sharing relation
        // before declaring any feedback ports.
        let mut retain_local = vec![history == AppendHistory::AllowLocal; self.0.layers.len()];
        for layer in &self.0.layers {
            if let Gemma4KvSource::Shared { source_layer, .. } = &layer.attn.kv {
                let owner = &self.0.layers[*source_layer].attn;
                retain_local[*source_layer] &= matches!(
                    (&owner.window, &layer.attn.window),
                    (Some(owner), Some(reader)) if reader.width() <= owner.width()
                );
            }
        }
        let mut past_caches: Vec<Option<KvCache>> = Vec::with_capacity(self.0.layers.len());
        for (i, layer) in self.0.layers.iter().enumerate() {
            match &layer.attn.kv {
                Gemma4KvSource::Own { .. } => {
                    let name = format!("gemma4.{i}.kv");
                    let local = layer.attn.window.as_ref().filter(|_| retain_local[i]);
                    let positive = |size| {
                        NonZeroUsize::new(size).ok_or_else(|| {
                            MobiusError::InvalidArgument(format!(
                                "Gemma4 layer {i} requires positive KV heads, width and capacity"
                            ))
                        })
                    };
                    let shape = KvSpec {
                        batch: 1.into(),
                        heads: positive(layer.attn.kv_heads)?,
                        key_width: positive(layer.attn.head_width)?,
                        value_width: positive(layer.attn.head_width)?,
                        capacity: positive(
                            local.map_or(context, |window| window.width().min(context)),
                        )?,
                    };
                    let cache = if local.is_some() {
                        let past = graph.symbol("local_past_tokens")?;
                        graph.local_kv_input(&name, i, shape, past, true)?
                    } else {
                        let past = graph.symbol("past_tokens")?;
                        graph.kv_input(&name, i, shape, past)?
                    };
                    past_caches.push(Some(cache));
                }
                Gemma4KvSource::Shared { .. } => {
                    past_caches.push(None);
                }
            }
        }

        let mut op = graph.ops();
        let has_shared_kv = self
            .0
            .layers
            .iter()
            .any(|l| matches!(l.attn.kv, Gemma4KvSource::Shared { .. }));
        let attn_mask_4d = attention_mask
            .as_ref()
            .map(|mask| op.kv_padding(mask))
            .transpose()?;
        let valid_len_1d = if let (Some(mask), true) = (&attention_mask, has_shared_kv) {
            Some(op.onnx(
                "ReduceSum",
                &[Input::Value(mask), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )?)
        } else {
            None
        };
        let mut hidden = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let raw = op.with_scope("model/embed_tokens", |op| {
                    TokenEmbedding::new(self.0.embedding.clone())?.forward(op, input.clone())
                })?;
                let gain = (self.0.hidden as f32).sqrt();
                op.onnx("Mul", &[(&raw).into(), Input::F32(gain)], &[])?
            }
            SequenceInputKind::InputsEmbeds => input.clone(),
        };

        // Optional Per-Layer Embeddings (`gemma4.cpp:193-219,583-606`)
        let ple_all = if let Some(ple) = &self.0.ple {
            let n_layers = self.0.layers.len() as i64;
            let ple_dim = ple.dim as i64;
            let ple_tok = op.with_scope("model/ple_embed", |op| {
                let raw = TokenEmbedding::new(ple.tok_embd.clone())?.forward(op, input.clone())?;
                let scale = (ple.dim as f32).sqrt() / std::f32::consts::SQRT_2;
                let scaled = op.onnx("Mul", &[(&raw).into(), Input::F32(scale)], &[])?;
                op.reshape_to(&scaled, &[0, 0, n_layers, ple_dim])
            })?;
            let ple_proj = op.with_scope("model/ple_proj", |op| {
                let proj = ple.model_proj.forward(op, hidden.clone())?;
                let proj = op.reshape_to(&proj, &[0, 0, n_layers, ple_dim])?;
                let proj_eps = self.0.epsilon * (self.0.hidden as f32);
                let norm_w = read_parameter(op, &ple.proj_norm, DataType::Float32)?;
                let norm_w = op.onnx(
                    "Mul",
                    &[
                        (&norm_w).into(),
                        Input::F32(std::f32::consts::FRAC_1_SQRT_2),
                    ],
                    &[],
                )?;
                rms_norm(op, &proj, &norm_w, -1, proj_eps)
            })?;
            Some(op.add(&ple_proj, &ple_tok)?)
        } else {
            None
        };

        let mut presents = Vec::new();
        let mut shared_kv_bank: Vec<Option<KvBank>> = vec![None; self.0.layers.len()];
        // Layers after the last KV-producing layer only feed the selected
        // output rows (`gemma4.cpp` selects `inp_out_ids` at the same point),
        // so they run on the output-row suffix instead of the whole chunk.
        let prune_after = self
            .0
            .layers
            .iter()
            .rposition(|l| matches!(l.attn.kv, Gemma4KvSource::Own { .. }))
            .filter(|&il| il + 1 < self.0.layers.len() && logits_indices.is_some());
        let mut layer_positions = positions.clone();
        let mut layer_ple = ple_all.clone();
        let mut logits_rows = logits_indices.clone();
        let mut row_shift: Option<Value> = None;
        let mut shifted_length: Option<(Value, Value, Value)> = None;
        let hidden = op.with_scope("model", |op| {
            for (il, (layer, past_kv)) in self.0.layers.iter().zip(past_caches).enumerate() {
                let (next_hidden, out_kv) = op.with_scope(format!("layers.{il}"), |op| {
                    let residual = hidden.clone();
                    let normed = op.with_scope("input_layernorm", |op| {
                        layer.attn_norm.forward(op, hidden.clone())
                    })?;
                    let (attn_proj, present_kv) = op.with_scope("self_attn", |op| {
                        let a = &layer.attn;
                        let norm_head = |op: &mut OpBuilder<'_>,
                                         v: Value,
                                         heads: usize,
                                         norm: &RmsNorm|
                         -> Result<Value> {
                            let v = op.reshape_to(&v, &[0, 0, heads as i64, a.head_width as i64])?;
                            let v = norm.forward(op, v)?;
                            op.reshape_to(&v, &[0, 0, -1])
                        };
                        match (&a.kv, past_kv) {
                            (Gemma4KvSource::Own { qkv, k_norm }, Some(cache)) => {
                                let (q_raw, k_raw, v_raw) = match qkv {
                                    Gemma4Qkv::Fused(proj) => {
                                        let p = proj.forward(op, normed.clone())?;
                                        (p.query, p.key, p.value)
                                    }
                                    Gemma4Qkv::Separate { q, k, v } => {
                                        let q_out = q.forward(op, normed.clone())?;
                                        let k_out = k.forward(op, normed.clone())?;
                                        let v_out = match v {
                                            Some(vp) => vp.forward(op, normed.clone())?,
                                            None => k_out.clone(),
                                        };
                                        (q_out, k_out, v_out)
                                    }
                                };
                                let q = norm_head(op, q_raw, a.heads, &a.q_norm)?;
                                // A tied V reads the same projected heads before K normalization.
                                let shape = [0, 0, a.kv_heads as i64, a.head_width as i64];
                                let k_4d = op.reshape_to(&k_raw, &shape)?;
                                let v_4d = if k_raw == v_raw {
                                    k_4d.clone()
                                } else {
                                    op.reshape_to(&v_raw, &shape)?
                                };
                                let k = k_norm.forward(op, k_4d)?;
                                let k = op.reshape_to(&k, &[0, 0, -1])?;
                                // Gemma 4 applies weightless per-head RMSNorm to V.
                                let v_norm = crate::nn::unit_rms_norm(op, &v_4d, a.epsilon)?;
                                let v = op.reshape_to(&v_norm, &[0, 0, -1])?;
                                let (cos, sin) = a.rotary.phases(op, &layer_positions)?;
                                let q = a.rotary.rotate(op, &q, &cos, &sin, a.heads)?;
                                let k = a.rotary.rotate(op, &k, &cos, &sin, a.kv_heads)?;
                                let (context, present) = dense::causal_attention_with_pending_state(
                                    op,
                                    q,
                                    k,
                                    v,
                                    &cache,
                                    CausalAttentionOptions {
                                        query_heads: a.heads,
                                        kv_heads: a.kv_heads,
                                        scale: Some(1.0),
                                        softcap: None,
                                        sinks: None,
                                        mask: CausalAttentionMask::AppendOrder {
                                            mask: attn_mask_4d.as_ref(),
                                            window: a.window.as_ref(),
                                        },
                                    },
                                )?;
                                let out = op.with_scope("o_proj", |op| a.out.forward(op, context))?;
                                Ok((out, Some((cache, present))))
                            }
                            (
                                Gemma4KvSource::Shared {
                                    q_proj,
                                    source_layer,
                                },
                                None,
                            ) => {
                                let src = shared_kv_bank[*source_layer].as_ref().ok_or_else(|| {
                                    MobiusError::InvalidArgument(format!(
                                        "Gemma 4 layer {il} references KV source layer {source_layer} which has no KV output"
                                    ))
                                })?;
                                let q_raw = q_proj.forward(op, normed.clone())?;
                                let q = norm_head(op, q_raw, a.heads, &a.q_norm)?;
                                let (cos, sin) = a.rotary.phases(op, &layer_positions)?;
                                let q = a.rotary.rotate(op, &q, &cos, &sin, a.heads)?;
                                // Reshape Q to 4D [B, H_q, T_q, D] to attend directly over 4D shared K/V
                                let q_4d = op.reshape_to(
                                    &q,
                                    &[0, 0, a.heads as i64, a.head_width as i64],
                                )?;
                                let q_4d = op.transpose(&q_4d, &[0, 2, 1, 3])?;
                                let [k_4d, v_4d] = src.operands();
                                // The external KV cache is batch one. Shape returns its
                                // actual retained length as an int64 vector, including
                                // when a local cache is shorter than the global history.
                                let valid_len = match &valid_len_1d {
                                    Some(length) => length.clone(),
                                    None => op.onnx("Shape", &[k_4d.into()], &[
                                        ("start", Attribute::Int(2)), ("end", Attribute::Int(3))
                                    ])?,
                                };
                                // A negative shifted length means every block row
                                // already has an empty causal window.
                                let valid_len = match &row_shift {
                                    Some(shift) => {
                                        // A local source may have a different retained length.
                                        if let Some((length, offset, result)) = &shifted_length
                                            && length == &valid_len && offset == shift
                                        {
                                            result.clone()
                                        } else {
                                            let shifted = op.add(&valid_len, shift)?;
                                            let clipped = op.onnx("Max", &[(&shifted).into(), Input::I64(0)], &[])?;
                                            shifted_length = Some((valid_len, shift.clone(), clipped.clone()));
                                            clipped
                                        }
                                    }
                                    None => valid_len,
                                };
                                let mut attrs = vec![
                                    ("is_causal", Attribute::Int(1)),
                                    ("scale", Attribute::Float(1.0)),
                                ];
                                if let Some(window) = &a.window {
                                    attrs.push((
                                        "left_window_size",
                                        Attribute::Int(window.left_extent()),
                                    ));
                                }
                                let ctx_4d = op.onnx(
                                    "Attention",
                                    &[
                                        (&q_4d).into(),
                                        k_4d.into(),
                                        v_4d.into(),
                                        Input::Missing,
                                        Input::Missing,
                                        Input::Missing,
                                        (&valid_len).into(),
                                    ],
                                    &attrs,
                                )?;
                                let ctx_bthd = op.transpose(&ctx_4d, &[0, 2, 1, 3])?;
                                let context = op.reshape_to(&ctx_bthd, &[0, 0, -1])?;
                                let out = op.with_scope("o_proj", |op| a.out.forward(op, context))?;
                                Ok((out, None))
                            }
                            _ => Err(MobiusError::InvalidArgument(format!(
                                "Gemma 4 layer {il}: mismatched KV source vs cache slot"
                            ))),
                        }
                    })?;
                    let attn_normed = op.with_scope("post_attention_layernorm", |op| {
                        layer.attn_post_norm.forward(op, attn_proj)
                    })?;
                    let attn_out = op.add(&residual, &attn_normed)?;

                    let ffn_raw = op.with_scope("mlp", |op| match &layer.ffn {
                        Gemma4Ffn::Dense { pre_norm, mlp } => {
                            let x = pre_norm.forward(op, attn_out.clone())?;
                            mlp.forward(op, x)
                        }
                        Gemma4Ffn::ParallelDenseMoe {
                            dense_pre_norm,
                            dense_mlp,
                            dense_post_norm,
                            moe_pre_norm,
                            router_scale,
                            moe,
                            moe_post_norm,
                        } => {
                            let d_in = dense_pre_norm.forward(op, attn_out.clone())?;
                            let d_out = dense_mlp.forward(op, d_in)?;
                            let d_out = dense_post_norm.forward(op, d_out)?;

                            let m_in = moe_pre_norm.forward(op, attn_out.clone())?;
                            // Gemma 4 custom router input (`gemma4.cpp:393-396`):
                            //   tmp = weightless_rms(attn_out) * (1 / sqrt(hidden)) * ffn_gate_inp.scale
                            let r_rms = crate::nn::unit_rms_norm(op, &attn_out, self.0.epsilon)?;
                            let r_scaled = op.onnx(
                                "Mul",
                                &[(&r_rms).into(), Input::F32(1.0 / (self.0.hidden as f32).sqrt())],
                                &[],
                            )?;
                            let r_w = read_parameter(op, router_scale, DataType::Float32)?;
                            let r_in = op.mul(&r_scaled, &r_w)?;
                            let m_out = moe.forward_with_router_input(op, m_in, r_in)?;
                            let m_out = moe_post_norm.forward(op, m_out)?;
                            op.add(&d_out, &m_out)
                        }
                    })?;
                    let ffn_normed = op.with_scope("post_feedforward_layernorm", |op| {
                        layer.ffn_post_norm.forward(op, ffn_raw)
                    })?;
                    let mut cur = op.add(&attn_out, &ffn_normed)?;

                    // Optional per-layer embedding injection (`gemma4.cpp:441-463`)
                    if let (Some(ple_layer), Some(ple_tensor)) = (&layer.ple, &layer_ple) {
                        cur = op.with_scope("ple", |op| {
                            let pe_in = cur.clone();
                            let gate = ple_layer.inp_gate.forward(op, cur)?;
                            let slice = op.onnx(
                                "Gather",
                                &[ple_tensor.into(), Input::I64(il as i64)],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let gated = Activation::GeluTanh.gated(op, gate, slice)?;
                            let proj = ple_layer.proj.forward(op, gated)?;
                            let normed = ple_layer.post_norm.forward(op, proj)?;
                            op.add(&pe_in, &normed)
                        })?;
                    }

                    // Optional layer output scalar (`gemma4.cpp:466-469`)
                    if let Some(scale_param) = &layer.out_scale {
                        let s = read_parameter(op, scale_param, DataType::Float32)?;
                        cur = op.mul(&cur, &s)?;
                    }
                    Ok((cur, present_kv))
                })?;

                if let Some((cache, present)) = out_kv {
                    // Same-call readers see untrimmed K/V; only local feedback is sliced.
                    shared_kv_bank[il] = Some(present.bank().clone());
                    presents.push((cache, present.finish(op)?));
                }
                hidden = next_hidden;
                if prune_after == Some(il)
                    && let Some(indices) = &logits_indices
                {
                    let block = output_row_block(op, &hidden, indices)?;
                    let rows = |op: &mut OpBuilder<'_>, value: &Value| {
                        op.onnx(
                            "Gather",
                            &[value.into(), (&block.rows).into()],
                            &[("axis", Attribute::Int(1))],
                        )
                    };
                    hidden = rows(op, &hidden)?;
                    layer_positions = rows(op, &layer_positions)?;
                    if let Some(ple) = &layer_ple {
                        layer_ple = Some(rows(op, ple)?);
                    }
                    logits_rows = Some(block.logits_indices);
                    row_shift = Some(block.shift);
                }
            }
            op.with_scope("norm", |op| self.0.output_norm.forward(op, hidden))
        })?;

        let logits_hidden = match &logits_rows {
            Some(indices) => op.with_scope("lm_head", |op| {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", Attribute::Int(1))],
                )
            })?,
            None => hidden.clone(),
        };
        let logits = op.with_scope("lm_head", |op| {
            let raw = self.0.output.forward(op, logits_hidden.clone())?;
            match &self.0.final_softcap {
                Some(cap) => cap.forward(op, raw),
                None => Ok(raw),
            }
        })?;

        graph.output("logits", &logits)?;
        // Once layers after the last KV-producing layer run on the requested
        // row block, only the requested rows' final hidden states exist.
        let last_hidden = if row_shift.is_some() {
            &logits_hidden
        } else {
            &hidden
        };
        graph.output("last_hidden_state", last_hidden)?;
        for (cache, next) in presents {
            graph.kv_output(&cache, &next)?;
        }
        let (graph, mut groups) = graph.finish_component()?.into_parts();

        let names: BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for group in &mut groups {
            group.recovery.coordinate_with = names
                .iter()
                .filter(|n| **n != group.name)
                .cloned()
                .collect();
        }
        let (kv, bounded): (Vec<_>, Vec<_>) = groups
            .iter()
            .flat_map(|g| &g.ports)
            .cloned()
            .partition(|p| p.role.is_some());
        let mut decoder = head_major_decoder_io(task.sequence_source, &kv);
        decoder.attention_mask_input = attention_mask_input.map(str::to_owned);
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.state_groups = groups;
        if !bounded.is_empty() {
            decoder.state_pairs = Some(
                bounded
                    .into_iter()
                    .map(|p| nxrt_metadata::LoopStatePair {
                        input: p.input,
                        output: p.output,
                    })
                    .collect(),
            );
        }
        Ok(BuiltModel {
            graph,
            decoder,
            source_bindings: self.0.sources.clone(),
            input_embedding: self.0.embedding.binding().clone(),
            input_vocab: self.0.vocab,
            output_vocab: self.0.output.output_width(),
            max_sequence_length: context,
        })
    }
}
