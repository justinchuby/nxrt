//! DFlash2 parallel block-diffusion speculative drafter ONNX graphs.
//!
//! Produces two stateless, whole-graph-fusable ONNX graphs sharing the same
//! 5-layer SWA context KV buffers managed by the Engine's `DFlash2Runner`:
//!
//! 1. **Inject graph**: projects concatenated trunk hidden tap features
//!    `[1, M, n_taps * hidden]` through `fc` + `enc.output_norm` and per-layer
//!    `(attn_k, attn_k_norm, RoPE)` and `attn_v`, returning `inject_k.{l}` and
//!    `inject_v.{l}` (`[1, kv_heads, M, head_dim]`).
//! 2. **Draft graph**: fixed static block shape `B = block_size` (8) and fixed
//!    SWA ring capacity `C = sliding_window` (2048). Runs the 5-layer dense
//!    Transformer with dynamic local causal convolution (`k = 2, g = 16`),
//!    cache-aware non-causal GQA `Attention` over `[ctx_kv, block_kv]`, shared
//!    trunk LM head, `selector_hidden`, and native `TopK(k = selector_top_k)`
//!    over only the `pred_positions` the proposer reads, emitting
//!    `cand_vals [1, P, K]`, `cand_ids [1, P, K]`, and `gate [1, P, rank]`
//!    (`P <= B - 1`, a few KiB of readback). `pred_positions` must hold indices
//!    in `0..P` (no negative indices): the last layer computes only block rows
//!    `0..=P`.

use std::collections::BTreeMap;

use nxrt_ir::{Attribute, DataType, Graph, TensorData};

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{Activation, Linear, RmsNorm, read_parameter, read_parameter_rows},
};

fn invalid(msg: impl Into<String>) -> MobiusError {
    MobiusError::InvalidArgument(msg.into())
}

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Metadata {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub rms_epsilon: f32,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub logit_scale: f32,
    pub sliding_window: usize,
    pub causal_attn: bool,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub target_layers: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct DFlash2ConvRoles {
    pub base: TensorBinding,
    pub proj: TensorBinding,
}

#[derive(Clone, Debug)]
pub struct DFlash2LayerRoles {
    pub attn_norm: TensorBinding,
    pub attn_q: TensorBinding,
    pub attn_k: TensorBinding,
    pub attn_v: TensorBinding,
    pub attn_output: TensorBinding,
    pub attn_q_norm: TensorBinding,
    pub attn_k_norm: TensorBinding,
    pub attn_conv: Option<DFlash2ConvRoles>,
    pub ffn_norm: TensorBinding,
    pub ffn_gate: TensorBinding,
    pub ffn_up: TensorBinding,
    pub ffn_down: TensorBinding,
    pub ffn_conv: Option<DFlash2ConvRoles>,
}

#[derive(Clone, Debug)]
pub struct DFlash2Roles {
    pub token_embd: TensorBinding,
    pub output_head: TensorBinding,
    pub fc: TensorBinding,
    pub enc_output_norm: TensorBinding,
    pub output_norm: TensorBinding,
    pub selector_hidden: TensorBinding,
    pub selector_predecessor: TensorBinding,
    pub selector_successor: TensorBinding,
    pub layers: Vec<DFlash2LayerRoles>,
    /// Scalar F32 output multipliers keyed by the projection weight they scale
    /// (for example NVFP4 `<role>.scale`).
    pub output_scales: BTreeMap<String, TensorBinding>,
}

#[derive(Clone, Debug)]
pub struct DFlash2Facts {
    metadata: DFlash2Metadata,
    roles: DFlash2Roles,
}

impl DFlash2Facts {
    pub fn new(metadata: DFlash2Metadata, roles: DFlash2Roles) -> Result<Self> {
        use super::proposal_facts::{head_geometry, weight_shape, width_product};
        let m = &metadata;
        let h = m.hidden_size;
        let family = "DFlash2";
        let (q, kv) = head_geometry(
            family,
            m.num_heads,
            m.num_kv_heads,
            m.head_dim,
            m.rope_dim,
            m.rope_base,
            m.rms_epsilon,
        )?;
        if m.num_layers == 0 || m.num_layers != roles.layers.len() {
            return Err(invalid(format!(
                "DFlash2 declares {} layers but binds {}; supply exactly one role set per layer",
                m.num_layers,
                roles.layers.len()
            )));
        }
        if !(2..=16).contains(&m.block_size)
            || m.sliding_window == 0
            || i64::try_from(m.sliding_window).is_err()
        {
            return Err(invalid(format!(
                "DFlash2 block size {} or window {} is unsupported; supply 2..=16 positions and a positive int64 window",
                m.block_size, m.sliding_window
            )));
        }
        if m.conv_group_size == 0 || !h.is_multiple_of(m.conv_group_size) {
            return Err(invalid(format!(
                "DFlash2 convolution group size {} must divide hidden size {h}",
                m.conv_group_size
            )));
        }
        if !(1..=64).contains(&m.selector_top_k)
            || m.selector_top_k > m.vocab_size
            || m.mask_token_id as usize >= m.vocab_size
            || !m.logit_scale.is_finite()
        {
            return Err(invalid(format!(
                "DFlash2 selector top-k {}, mask token {} or logit scale {} is invalid for vocabulary {}; use 1..=64 candidates within the vocabulary, an in-range ID and finite scale",
                m.selector_top_k, m.mask_token_id, m.logit_scale, m.vocab_size
            )));
        }
        let enc = width_product(family, "encoder width", &[m.target_layers.len(), h])?;
        let conv = width_product(
            family,
            "convolution projection width",
            &[2, m.conv_kernel_size, h / m.conv_group_size],
        )?;
        let r = &roles;
        for (binding, shape) in [
            (&r.token_embd, vec![m.vocab_size, h]),
            (&r.output_head, vec![m.vocab_size, h]),
            (&r.fc, vec![h, enc]),
            (&r.enc_output_norm, vec![h]),
            (&r.output_norm, vec![h]),
            (&r.selector_hidden, vec![m.selector_rank, h]),
            (&r.selector_predecessor, vec![m.vocab_size, m.selector_rank]),
            (&r.selector_successor, vec![m.vocab_size, m.selector_rank]),
        ] {
            weight_shape(family, binding, &shape)?;
        }
        for l in &r.layers {
            for (binding, shape) in [
                (&l.attn_norm, vec![h]),
                (&l.attn_q, vec![q, h]),
                (&l.attn_k, vec![kv, h]),
                (&l.attn_v, vec![kv, h]),
                (&l.attn_output, vec![h, q]),
                (&l.attn_q_norm, vec![m.head_dim]),
                (&l.attn_k_norm, vec![m.head_dim]),
                (&l.ffn_norm, vec![h]),
                (&l.ffn_gate, vec![m.ffn_size, h]),
                (&l.ffn_up, vec![m.ffn_size, h]),
                (&l.ffn_down, vec![h, m.ffn_size]),
            ] {
                weight_shape(family, binding, &shape)?;
            }
            for c in [&l.attn_conv, &l.ffn_conv].into_iter().flatten() {
                weight_shape(family, &c.base, &[2, m.conv_kernel_size, h])?;
                weight_shape(family, &c.proj, &[conv, h])?;
            }
        }
        let projections: Vec<&TensorBinding> = [&r.fc, &r.output_head, &r.selector_hidden]
            .into_iter()
            .chain(r.layers.iter().flat_map(|l| {
                [
                    &l.attn_q,
                    &l.attn_k,
                    &l.attn_v,
                    &l.attn_output,
                    &l.ffn_gate,
                    &l.ffn_up,
                    &l.ffn_down,
                ]
                .into_iter()
                .chain(
                    [&l.attn_conv, &l.ffn_conv]
                        .into_iter()
                        .flatten()
                        .map(|c| &c.proj),
                )
            }))
            .collect();
        for (weight, scale) in &r.output_scales {
            if !projections.iter().any(|p| &p.name == weight) {
                return Err(invalid(format!(
                    "DFlash2 output scale {:?} names {weight:?}, which is not a bound projection; remove the scale or bind its projection",
                    scale.name
                )));
            }
            if scale.storage_dtype != DataType::Float32 || scale.packed_format.is_some() {
                return Err(invalid(format!(
                    "DFlash2 output scale {:?} must be plain F32, got {:?}; supply a single F32 multiplier",
                    scale.name, scale.storage_dtype
                )));
            }
            weight_shape(family, scale, &[1])?;
        }
        Ok(Self { metadata, roles })
    }

    fn inject_bindings(&self) -> Vec<TensorBinding> {
        let r = &self.roles;
        distinct_bindings(
            r.with_scales(
                [&r.fc, &r.enc_output_norm].into_iter().chain(
                    r.layers
                        .iter()
                        .flat_map(|l| [&l.attn_k, &l.attn_v, &l.attn_k_norm]),
                ),
            ),
        )
    }

    fn draft_bindings(&self) -> Vec<TensorBinding> {
        let r = &self.roles;
        distinct_bindings(
            r.with_scales(
                [
                    &r.token_embd,
                    &r.output_head,
                    &r.output_norm,
                    &r.selector_hidden,
                ]
                .into_iter()
                .chain(r.layers.iter().flat_map(|l| {
                    [
                        &l.attn_norm,
                        &l.attn_q,
                        &l.attn_k,
                        &l.attn_v,
                        &l.attn_output,
                        &l.attn_q_norm,
                        &l.attn_k_norm,
                        &l.ffn_norm,
                        &l.ffn_gate,
                        &l.ffn_up,
                        &l.ffn_down,
                    ]
                    .into_iter()
                    .chain(
                        [&l.attn_conv, &l.ffn_conv]
                            .into_iter()
                            .flatten()
                            .flat_map(|c| [&c.base, &c.proj]),
                    )
                })),
            ),
        )
    }
}

fn distinct_bindings<'a>(bindings: impl Iterator<Item = &'a TensorBinding>) -> Vec<TensorBinding> {
    let mut by_name = BTreeMap::new();
    for b in bindings {
        by_name.entry(&b.name).or_insert(b);
    }
    by_name.into_values().cloned().collect()
}

impl DFlash2Roles {
    fn with_scales<'a>(
        &'a self,
        bindings: impl Iterator<Item = &'a TensorBinding>,
    ) -> impl Iterator<Item = &'a TensorBinding> {
        bindings.flat_map(|b| std::iter::once(b).chain(self.output_scales.get(&b.name)))
    }
}

fn projection(roles: &DFlash2Roles, weight: &TensorBinding) -> Result<Linear> {
    let linear = Linear::new(Parameter::new(weight.clone()), None, DataType::Float32)?;
    match roles.output_scales.get(&weight.name) {
        Some(scale) => linear.with_output_scale(Parameter::new(scale.clone())),
        None => Ok(linear),
    }
}

pub struct BuiltDFlash2Models {
    pub inject_graph: Graph,
    pub inject_bindings: Vec<TensorBinding>,
    pub draft_graph: Graph,
    pub draft_bindings: Vec<TensorBinding>,
    pub metadata: DFlash2Metadata,
}

fn slice_axis(
    op: &mut OpBuilder<'_>,
    value: &Value,
    start: i64,
    end: i64,
    axis: i64,
) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            value.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}

fn build_rope_cos_sin(
    op: &mut OpBuilder<'_>,
    positions: &Value,
    rope_dim: usize,
    rope_base: f64,
) -> Result<(Value, Value)> {
    let pos_f32 = op.cast(positions, DataType::Float32)?;
    let pos_f32 = op.onnx("Unsqueeze", &[(&pos_f32).into(), Input::Ints(&[-1])], &[])?;
    let half = rope_dim / 2;
    let mut freqs = Vec::with_capacity(half * std::mem::size_of::<f32>());
    for j in 0..half {
        let f = rope_base.powf(-2.0 * j as f64 / rope_dim as f64) as f32;
        freqs.extend_from_slice(&f.to_le_bytes());
    }
    let freq_tensor = TensorData::from_raw(DataType::Float32, vec![half], freqs);
    let angle = op.onnx(
        "Mul",
        &[(&pos_f32).into(), Input::Tensor(&freq_tensor)],
        &[],
    )?;
    let angle = op.onnx(
        "Concat",
        &[(&angle).into(), (&angle).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let cos = op.unary("Cos", &angle)?;
    let sin = op.unary("Sin", &angle)?;
    // Unsqueeze head axis so cos/sin broadcast with [1, S, heads, rope_dim].
    let cos = op.onnx("Unsqueeze", &[(&cos).into(), Input::Ints(&[2])], &[])?;
    let sin = op.onnx("Unsqueeze", &[(&sin).into(), Input::Ints(&[2])], &[])?;
    Ok((cos, sin))
}

/// Apply NeoX half-split rotary embedding to `x: [1, S, heads, head_dim]`.
fn apply_rope(
    op: &mut OpBuilder<'_>,
    x: &Value,
    cos: &Value,
    sin: &Value,
    head_dim: usize,
    rope_dim: usize,
) -> Result<Value> {
    let r = rope_dim as i64;
    let rotating = if rope_dim == head_dim {
        x.clone()
    } else {
        slice_axis(op, x, 0, r, -1)?
    };
    let left = slice_axis(op, &rotating, 0, r / 2, -1)?;
    let right = slice_axis(op, &rotating, r / 2, r, -1)?;
    let neg_right = op.unary("Neg", &right)?;
    let swapped = op.onnx(
        "Concat",
        &[(&neg_right).into(), (&left).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let a = op.onnx("Mul", &[(&rotating).into(), cos.into()], &[])?;
    let b = op.onnx("Mul", &[(&swapped).into(), sin.into()], &[])?;
    let rotated = op.add(&a, &b)?;
    if rope_dim == head_dim {
        Ok(rotated)
    } else {
        let pass = slice_axis(op, x, r, head_dim as i64, -1)?;
        op.onnx(
            "Concat",
            &[(&rotated).into(), (&pass).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
}

/// DFlash2 dynamic local causal convolution within one `block_size`-token block.
///
/// Exact ONNX equivalent of `llama_model_dflash::build_dflash2_conv`:
/// - `hidden`: `[1, R, H]`, the first `R <= B` rows of the block
/// - `dynamic`: `[1, R, 2 * K * G]` where `G = H / group_size`
/// - `base`: `[2, K, H]` (plain F32)
/// - `side`: `0` (pre-op conv) or `1` (post-op conv)
///
/// The convolution is causal, so row `p` reads only rows `p - K + 1 ..= p`;
/// a block prefix therefore yields that prefix of the full-block result.
#[allow(clippy::too_many_arguments)]
fn build_dflash2_conv(
    op: &mut OpBuilder<'_>,
    hidden: &Value,
    dynamic: &Value,
    base_param: &Parameter,
    side: usize,
    block_size: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
) -> Result<Value> {
    let h = hidden_size as i64;
    let k = kernel_size as i64;
    let g = (hidden_size / group_size) as i64;
    let gs = group_size as i64;

    // dynamic [1, R, 2*K*G] -> rank-4 [R, 2, K, G] -> slice side -> [R, K, G, 1]
    // -> Expand [R, K, G, GS] -> [1, R, K, H] (stays <= 4D for Drift Metal whole-graph).
    // Both sides select from the same projected coefficient bank.
    let mut key = b"dflash2.coefficients".to_vec();
    key.extend_from_slice(&k.to_le_bytes());
    key.extend_from_slice(&g.to_le_bytes());
    let coeffs = op.memo_value(dynamic, key, |op| op.reshape_to(dynamic, &[-1, 2, k, g]))?;
    let coeffs_side = slice_axis(op, &coeffs, side as i64, side as i64 + 1, 1)?;
    let coeffs_side = op.reshape_to(&coeffs_side, &[-1, k, g, 1])?;
    let coeff_expanded = op.onnx(
        "Expand",
        &[(&coeffs_side).into(), Input::Ints(&[1, k, g, gs])],
        &[],
    )?;
    let coeff_all = op.reshape_to(&coeff_expanded, &[1, -1, k, h])?;

    // base [2, K, H] -> slice side -> [1, 1, K, H]
    let base_val = read_parameter(op, base_param, DataType::Float32)?;
    let base_side = slice_axis(op, &base_val, side as i64, side as i64 + 1, 0)?;
    let base_side = op.reshape_to(&base_side, &[1, 1, k, h])?;

    let weight_all = op.add(&coeff_all, &base_side)?;
    let n_taps = kernel_size.min(block_size);

    let mut result: Option<Value> = None;
    for tap in 0..n_taps {
        let values = if tap == 0 {
            hidden.clone()
        } else {
            // Shift down by `tap` rows: prepend zeros, then drop the last `tap`
            // rows, which also covers a prefix shorter than `tap`.
            let zeros = TensorData::from_raw(
                DataType::Float32,
                vec![1, tap, hidden_size],
                vec![0u8; tap * hidden_size * std::mem::size_of::<f32>()],
            );
            let padded = op.onnx(
                "Concat",
                &[Input::Tensor(&zeros), hidden.into()],
                &[("axis", Attribute::Int(1))],
            )?;
            slice_axis(op, &padded, 0, -(tap as i64), 1)?
        };
        let w_tap = slice_axis(op, &weight_all, tap as i64, tap as i64 + 1, 2)?;
        let w_tap = op.reshape_to(&w_tap, &[1, -1, h])?;
        let term = op.onnx("Mul", &[(&w_tap).into(), (&values).into()], &[])?;
        result = Some(match result {
            Some(acc) => op.add(&acc, &term)?,
            None => term,
        });
    }
    result.ok_or_else(|| invalid("DFlash2 conv requires at least 1 tap"))
}

fn build_inject_graph(facts: &DFlash2Facts, limits: Limits) -> Result<Graph> {
    let m = &facts.metadata;
    let facts = &facts.roles;
    let enc_in = m.target_layers.len() * m.hidden_size;
    let mut graph = GraphBuilder::new(limits);
    let seq = graph.symbol("inject_tokens")?;
    let target_features = graph.input(
        "target_features",
        DataType::Float32,
        vec![1.into(), seq, enc_in.into()],
    )?;
    let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), seq])?;

    let mut op = graph.ops();
    let (cos, sin) = build_rope_cos_sin(&mut op, &positions, m.rope_dim, m.rope_base)?;

    let fc = projection(facts, &facts.fc)?;
    let enc_norm = RmsNorm::new(
        Parameter::new(facts.enc_output_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let inp_g = fc.forward(&mut op, target_features)?;
    let inp_g = enc_norm.forward(&mut op, inp_g)?;

    let mut outs = Vec::with_capacity(m.num_layers * 2);
    for (i, layer) in facts.layers.iter().enumerate() {
        let wk = projection(facts, &layer.attn_k)?;
        let wv = projection(facts, &layer.attn_v)?;
        let k_norm = RmsNorm::new(
            Parameter::new(layer.attn_k_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let k = wk.forward(&mut op, inp_g.clone())?;
        let v = wv.forward(&mut op, inp_g.clone())?;
        let k = op.reshape_to(&k, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
        let v = op.reshape_to(&v, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
        let k = k_norm.forward(&mut op, k)?;
        let k = apply_rope(&mut op, &k, &cos, &sin, m.head_dim, m.rope_dim)?;
        let k = op.onnx(
            "Transpose",
            &[(&k).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let v = op.onnx(
            "Transpose",
            &[(&v).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        outs.push((format!("inject_k.{i}"), k));
        outs.push((format!("inject_v.{i}"), v));
    }
    for (name, val) in outs {
        graph.output(&name, &val)?;
    }
    graph.finish()
}

fn build_draft_graph(facts: &DFlash2Facts, limits: Limits) -> Result<Graph> {
    let m = &facts.metadata;
    let facts = &facts.roles;
    let b = m.block_size as i64;
    let q_width = (m.num_heads * m.head_dim) as i64;
    let kq_scale = 1.0f32 / (m.head_dim as f32).sqrt();

    let mut graph = GraphBuilder::new(limits);
    let ctx_seq = graph.symbol("ctx_tokens")?;
    let total_seq = graph.symbol("total_tokens")?;
    let input_ids = graph.input(
        "input_ids",
        DataType::Int64,
        vec![1.into(), m.block_size.into()],
    )?;
    let positions = graph.input(
        "position_ids",
        DataType::Int64,
        vec![1.into(), m.block_size.into()],
    )?;
    let attn_mask = graph.input(
        "attention_mask",
        DataType::Float32,
        vec![1.into(), 1.into(), m.block_size.into(), total_seq],
    )?;
    // Indices `0..P` into the predicted positions; its symbolic length `P`
    // (not data) sizes the LM head, selector and TopK, keeping shapes static
    // per call for whole-graph backends. The proposer reads no other rows.
    let pred_rows = graph.symbol("pred_rows")?;
    let pred_positions = graph.input("pred_positions", DataType::Int64, vec![pred_rows])?;
    let mut ctx_kv = Vec::with_capacity(m.num_layers);
    for i in 0..m.num_layers {
        let ck = graph.input(
            &format!("ctx_k.{i}"),
            DataType::Float32,
            vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
        )?;
        let cv = graph.input(
            &format!("ctx_v.{i}"),
            DataType::Float32,
            vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
        )?;
        ctx_kv.push((ck, cv));
    }

    let mut op = graph.ops();
    let (cos, sin) = build_rope_cos_sin(&mut op, &positions, m.rope_dim, m.rope_base)?;

    let embd_param = Parameter::new(facts.token_embd.clone());
    let mut hidden = read_parameter_rows(&mut op, &embd_param, &input_ids, DataType::Float32)?;

    // The proposer reads block rows `1..=P`. Attention is non-causal across the
    // block, so every layer's K/V needs all rows, but the last layer's queries
    // and everything after them are per-row or causal (the DFlash2 conv), so
    // that layer computes only the prefix `0..=P`.
    let pred_count = op.onnx("Shape", &[(&pred_positions).into()], &[])?;
    let rows_end = op.onnx("Add", &[(&pred_count).into(), Input::Ints(&[1])], &[])?;
    let last_layer = facts.layers.len().saturating_sub(1);

    for (i, layer) in facts.layers.iter().enumerate() {
        let prefix = |op: &mut OpBuilder<'_>, value: &Value, axis: i64| -> Result<Value> {
            if i == last_layer {
                op.onnx(
                    "Slice",
                    &[
                        value.into(),
                        Input::Ints(&[0]),
                        (&rows_end).into(),
                        Input::Ints(&[axis]),
                    ],
                    &[],
                )
            } else {
                Ok(value.clone())
            }
        };
        let attn_norm = RmsNorm::new(
            Parameter::new(layer.attn_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let mut x = attn_norm.forward(&mut op, hidden.clone())?;

        let attn_dyn = if let Some(DFlash2ConvRoles { base, proj }) = &layer.attn_conv {
            let proj_lin = projection(facts, proj)?;
            let dyn_val = proj_lin.forward(&mut op, x.clone())?;
            let base_p = Parameter::new(base.clone());
            x = build_dflash2_conv(
                &mut op,
                &x,
                &dyn_val,
                &base_p,
                0,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
            Some((dyn_val, base_p))
        } else {
            None
        };

        let wq = projection(facts, &layer.attn_q)?;
        let wk = projection(facts, &layer.attn_k)?;
        let wv = projection(facts, &layer.attn_v)?;
        let wo = projection(facts, &layer.attn_output)?;
        let q_norm = RmsNorm::new(
            Parameter::new(layer.attn_q_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let k_norm = RmsNorm::new(
            Parameter::new(layer.attn_k_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;

        let x_q = prefix(&mut op, &x, 1)?;
        let q = wq.forward(&mut op, x_q)?;
        let k = wk.forward(&mut op, x.clone())?;
        let v = wv.forward(&mut op, x)?;
        let q = op.reshape_to(&q, &[1, -1, m.num_heads as i64, m.head_dim as i64])?;
        let k = op.reshape_to(&k, &[1, b, m.num_kv_heads as i64, m.head_dim as i64])?;
        let v = op.reshape_to(&v, &[1, b, m.num_kv_heads as i64, m.head_dim as i64])?;
        let q = q_norm.forward(&mut op, q)?;
        let k = k_norm.forward(&mut op, k)?;
        let (q_cos, q_sin) = (prefix(&mut op, &cos, 1)?, prefix(&mut op, &sin, 1)?);
        let q = apply_rope(&mut op, &q, &q_cos, &q_sin, m.head_dim, m.rope_dim)?;
        let k = apply_rope(&mut op, &k, &cos, &sin, m.head_dim, m.rope_dim)?;

        let q = op.onnx(
            "Transpose",
            &[(&q).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let k = op.onnx(
            "Transpose",
            &[(&k).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let v = op.onnx(
            "Transpose",
            &[(&v).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;

        let (ck, cv) = &ctx_kv[i];
        let k_all = op.onnx(
            "Concat",
            &[ck.into(), (&k).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let v_all = op.onnx(
            "Concat",
            &[cv.into(), (&v).into()],
            &[("axis", Attribute::Int(2))],
        )?;

        let q_mask = prefix(&mut op, &attn_mask, 2)?;
        let context = op.onnx(
            "Attention",
            &[
                (&q).into(),
                (&k_all).into(),
                (&v_all).into(),
                (&q_mask).into(),
            ],
            &[("scale", Attribute::Float(kq_scale))],
        )?;
        let context = op.onnx(
            "Transpose",
            &[(&context).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let context = op.reshape_to(&context, &[1, -1, q_width])?;
        let mut attn_out = wo.forward(&mut op, context)?;
        if let Some((dyn_val, base_p)) = attn_dyn {
            let dyn_val = prefix(&mut op, &dyn_val, 1)?;
            attn_out = build_dflash2_conv(
                &mut op,
                &attn_out,
                &dyn_val,
                &base_p,
                1,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
        }
        let residual = prefix(&mut op, &hidden, 1)?;
        let ffn_inp = op.add(&attn_out, &residual)?;

        let ffn_norm = RmsNorm::new(
            Parameter::new(layer.ffn_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let mut h = ffn_norm.forward(&mut op, ffn_inp.clone())?;
        let ffn_dyn = if let Some(DFlash2ConvRoles { base, proj }) = &layer.ffn_conv {
            let proj_lin = projection(facts, proj)?;
            let dyn_val = proj_lin.forward(&mut op, h.clone())?;
            let base_p = Parameter::new(base.clone());
            h = build_dflash2_conv(
                &mut op,
                &h,
                &dyn_val,
                &base_p,
                0,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
            Some((dyn_val, base_p))
        } else {
            None
        };

        let w_gate = projection(facts, &layer.ffn_gate)?;
        let w_up = projection(facts, &layer.ffn_up)?;
        let w_down = projection(facts, &layer.ffn_down)?;
        let gate_act = w_gate.forward(&mut op, h.clone())?;
        let up_act = w_up.forward(&mut op, h)?;
        let gated = Activation::Silu.gated(&mut op, gate_act, up_act)?;
        let mut ffn_out = w_down.forward(&mut op, gated)?;
        if let Some((dyn_val, base_p)) = ffn_dyn {
            ffn_out = build_dflash2_conv(
                &mut op,
                &ffn_out,
                &dyn_val,
                &base_p,
                1,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
        }
        hidden = op.add(&ffn_out, &ffn_inp)?;
    }

    let final_norm = RmsNorm::new(
        Parameter::new(facts.output_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let final_h = final_norm.forward(&mut op, hidden)?;
    // Only positions 1..block_size predict draft tokens; skip projecting row 0
    // (anchor), and project just the `pred_positions` the proposer reads.
    let pred_h = slice_axis(&mut op, &final_h, 1, b, 1)?;
    let pred_h = op.onnx(
        "Gather",
        &[(&pred_h).into(), (&pred_positions).into()],
        &[("axis", Attribute::Int(1))],
    )?;

    let lm_head = projection(facts, &facts.output_head)?;
    let mut logits = lm_head.forward(&mut op, pred_h.clone())?;
    if (m.logit_scale - 1.0).abs() > f32::EPSILON && m.logit_scale != 0.0 {
        logits = op.onnx("Mul", &[(&logits).into(), Input::F32(m.logit_scale)], &[])?;
    }

    let sel_hidden = projection(facts, &facts.selector_hidden)?;
    let gate = sel_hidden.forward(&mut op, pred_h)?;

    let topk_out = op.onnx_multi(
        "TopK",
        2,
        &[(&logits).into(), Input::Ints(&[m.selector_top_k as i64])],
        &[("axis", Attribute::Int(-1))],
    )?;
    let cand_vals = topk_out[0].clone();
    let cand_ids = topk_out[1].clone();

    graph.output("cand_vals", &cand_vals)?;
    graph.output("cand_ids", &cand_ids)?;
    graph.output("gate", &gate)?;
    graph.finish()
}

pub fn build_dflash2_models(facts: &DFlash2Facts, limits: Limits) -> Result<BuiltDFlash2Models> {
    let inject_graph = build_inject_graph(facts, limits)?;
    let draft_graph = build_draft_graph(facts, limits)?;
    Ok(BuiltDFlash2Models {
        inject_graph,
        inject_bindings: facts.inject_bindings(),
        draft_graph,
        draft_bindings: facts.draft_bindings(),
        metadata: facts.metadata.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b_f32(name: &str, shape: &[usize]) -> TensorBinding {
        TensorBinding {
            name: name.to_owned(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        }
    }

    #[test]
    fn builds_dflash2_inject_and_draft_graphs_with_shared_trunk_weights() {
        let metadata = DFlash2Metadata {
            num_layers: 2,
            hidden_size: 32,
            ffn_size: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            rope_base: 10_000_000.0,
            rms_epsilon: 1e-6,
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 8,
            selector_rank: 16,
            selector_top_k: 4,
            logit_scale: 1.0,
            sliding_window: 64,
            causal_attn: true,
            mask_token_id: 63,
            vocab_size: 64,
            target_layers: vec![4, 8],
        };
        let mut layers = Vec::new();
        for i in 0..2 {
            layers.push(DFlash2LayerRoles {
                attn_norm: b_f32(&format!("blk.{i}.attn_norm.weight"), &[32]),
                attn_q: b_f32(&format!("blk.{i}.attn_q.weight"), &[32, 32]),
                attn_k: b_f32(&format!("blk.{i}.attn_k.weight"), &[16, 32]),
                attn_v: b_f32(&format!("blk.{i}.attn_v.weight"), &[16, 32]),
                attn_output: b_f32(&format!("blk.{i}.attn_output.weight"), &[32, 32]),
                attn_q_norm: b_f32(&format!("blk.{i}.attn_q_norm.weight"), &[8]),
                attn_k_norm: b_f32(&format!("blk.{i}.attn_k_norm.weight"), &[8]),
                attn_conv: Some(DFlash2ConvRoles {
                    base: b_f32(&format!("blk.{i}.attn_conv_base"), &[2, 2, 32]),
                    proj: b_f32(&format!("blk.{i}.attn_conv_proj.weight"), &[16, 32]),
                }),
                ffn_norm: b_f32(&format!("blk.{i}.ffn_norm.weight"), &[32]),
                ffn_gate: b_f32(&format!("blk.{i}.ffn_gate.weight"), &[64, 32]),
                ffn_up: b_f32(&format!("blk.{i}.ffn_up.weight"), &[64, 32]),
                ffn_down: b_f32(&format!("blk.{i}.ffn_down.weight"), &[32, 64]),
                ffn_conv: Some(DFlash2ConvRoles {
                    base: b_f32(&format!("blk.{i}.ffn_conv_base"), &[2, 2, 32]),
                    proj: b_f32(&format!("blk.{i}.ffn_conv_proj.weight"), &[16, 32]),
                }),
            });
        }
        let roles = DFlash2Roles {
            token_embd: b_f32("token_embd.weight", &[64, 32]),
            output_head: b_f32("output.weight", &[64, 32]),
            fc: b_f32("fc.weight", &[32, 64]),
            enc_output_norm: b_f32("enc.output_norm.weight", &[32]),
            output_norm: b_f32("output_norm.weight", &[32]),
            selector_hidden: b_f32("selector_hidden.weight", &[16, 32]),
            selector_predecessor: b_f32("selector_predecessor.weight", &[64, 16]),
            selector_successor: b_f32("selector_successor.weight", &[64, 16]),
            layers,
            output_scales: Default::default(),
        };
        let mut bad = metadata.clone();
        bad.num_layers += 1;
        let err = DFlash2Facts::new(bad, roles.clone()).unwrap_err();
        assert!(err.to_string().contains("one role set per layer"));
        let mut stray = roles.clone();
        stray.output_scales.insert(
            "blk.0.attn_norm.weight".into(),
            b_f32("blk.0.attn_norm.scale", &[1]),
        );
        let err = DFlash2Facts::new(metadata.clone(), stray).unwrap_err();
        assert!(err.to_string().contains("not a bound projection"));
        let mut scaled = roles.clone();
        scaled.output_scales.insert(
            "blk.0.attn_k.weight".into(),
            b_f32("blk.0.attn_k.scale", &[1]),
        );
        let scaled = DFlash2Facts::new(metadata.clone(), scaled).unwrap();
        for bindings in [scaled.inject_bindings(), scaled.draft_bindings()] {
            assert!(bindings.iter().any(|b| b.name == "blk.0.attn_k.scale"));
        }
        let facts = DFlash2Facts::new(metadata, roles).unwrap();
        let limits = Limits {
            max_nodes: 4096,
            max_inline_bytes: 1 << 20,
        };
        let built = build_dflash2_models(&facts, limits).unwrap();
        assert_eq!(built.inject_graph.inputs().len(), 2);
        assert_eq!(built.inject_graph.outputs().len(), 4);
        assert_eq!(built.draft_graph.inputs().len(), 4 + 4);
        let draft = &built.draft_graph;
        crate::quality::assert_clean(&built.inject_graph);
        crate::quality::assert_clean(draft);
        let mut banks = 0;
        for projection in draft.nodes().values().filter(|n| {
            n.op_type == "Gemm"
                && n.inputs()[1]
                    .and_then(|v| draft.value(v).name.as_deref())
                    .is_some_and(|name| name.ends_with("_conv_proj.weight"))
        }) {
            banks += 1;
            // The last attention also slices a shorter post-conv prefix.
            // Only compare views that read the full projection.
            assert_eq!(
                draft
                    .nodes()
                    .values()
                    .filter(|view| view.op_type == "Reshape"
                        && view.inputs()[0] == projection.outputs()[0])
                    .count(),
                1,
                "share the pre/post coefficient view"
            );
        }
        assert_eq!(banks, 4);
        let pred_positions = draft
            .inputs()
            .iter()
            .copied()
            .find(|&id| draft.value(id).name.as_deref() == Some("pred_positions"))
            .expect("draft graph exposes pred_positions");
        assert!(
            draft.nodes().values().any(|n| n.op_type == "Gather"
                && n.inputs().get(1).copied().flatten() == Some(pred_positions)),
            "the LM head must read only the pred_positions rows"
        );
        let pred_count = draft
            .nodes()
            .values()
            .find(|n| {
                n.op_type == "Shape"
                    && n.inputs().first().copied().flatten() == Some(pred_positions)
            })
            .and_then(|n| n.outputs().first().copied().flatten())
            .expect("the prefix length derives from the shape of pred_positions");
        let rows_end = draft
            .nodes()
            .values()
            .find(|n| {
                n.op_type == "Add" && n.inputs().first().copied().flatten() == Some(pred_count)
            })
            .and_then(|n| n.outputs().first().copied().flatten())
            .expect("the prefix spans rows 0..=P");
        assert!(
            draft
                .nodes()
                .values()
                .any(|n| n.op_type == "Slice"
                    && n.inputs().get(2).copied().flatten() == Some(rows_end)),
            "the last layer must compute only the block prefix the proposer reads"
        );
        assert_eq!(built.draft_graph.outputs().len(), 3);
        assert!(
            built
                .draft_graph
                .nodes()
                .values()
                .any(|n| n.op_type == "TopK")
        );
        assert!(
            built
                .draft_graph
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention")
        );
    }
}
