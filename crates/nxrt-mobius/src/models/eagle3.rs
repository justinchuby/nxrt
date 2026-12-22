//! EAGLE-3 speculative ONNX graphs (encoder + 1-layer decoder).
//!
//! Produces two stateless whole-graph-fusable ONNX graphs:
//! 1. **Encoder graph**: fuses 3 concatenated target hidden taps
//!    `[1, M, 3 * target_hidden]` through optional `enc.output_norm` + `fc` →
//!    `g_embeddings [1, M, hidden]`.
//! 2. **Decoder graph**: 1-layer EAGLE-3 decoder taking `input_ids [1, S]`,
//!    `g_embeddings [1, S, hidden]`, `position_ids [1, S]`,
//!    `attention_mask [1, 1, S, C + S]`, `ctx_k [1, kv_heads, C, head_dim]`,
//!    `ctx_v [1, kv_heads, C, head_dim]`, emitting `prenorm [1, S, hidden]`,
//!    `present_k`, `present_v`, and last-row `top1_id` (`ArgMax` in draft vocab).

use std::collections::BTreeMap;

use nxrt_ir::{Attribute, DataType, Graph, TensorData};

use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{Activation, Linear, RmsNorm, read_parameter_rows},
};

#[derive(Clone, Debug, PartialEq)]
pub struct Eagle3Metadata {
    pub hidden_size: usize,
    pub target_hidden_size: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub rms_epsilon: f32,
    pub norm_before_residual: bool,
    pub target_vocab_size: usize,
    pub draft_vocab_size: usize,
    pub target_layers: [usize; 3],
}

#[derive(Clone, Debug)]
pub struct Eagle3LayerRoles {
    pub attn_norm: TensorBinding,
    pub attn_norm_2: TensorBinding,
    pub attn_q: TensorBinding,
    pub attn_k: TensorBinding,
    pub attn_v: TensorBinding,
    pub attn_output: TensorBinding,
    pub ffn_norm: TensorBinding,
    pub ffn_gate: TensorBinding,
    pub ffn_up: TensorBinding,
    pub ffn_down: TensorBinding,
}

#[derive(Clone, Debug)]
pub struct Eagle3Roles {
    pub token_embd: TensorBinding,
    pub output_head: TensorBinding,
    pub fc: TensorBinding,
    pub enc_output_norm: Option<TensorBinding>,
    pub output_norm: TensorBinding,
    pub layer: Eagle3LayerRoles,
}

#[derive(Clone, Debug)]
pub struct Eagle3Facts {
    metadata: Eagle3Metadata,
    roles: Eagle3Roles,
}

impl Eagle3Facts {
    pub fn new(metadata: Eagle3Metadata, roles: Eagle3Roles) -> Result<Self> {
        use super::proposal_facts::{head_geometry, weight_shape, width_product};
        let m = &metadata;
        let family = "EAGLE-3";
        let (q, kv) = head_geometry(
            family,
            m.num_heads,
            m.num_kv_heads,
            m.head_dim,
            m.rope_dim,
            m.rope_base,
            m.rms_epsilon,
        )?;
        let h = m.hidden_size;
        let enc = width_product(family, "encoder width", &[3, m.target_hidden_size])?;
        let attn = width_product(family, "attention input width", &[2, h])?;
        let r = &roles;
        let l = &r.layer;
        for (binding, shape) in [
            (&r.token_embd, vec![m.target_vocab_size, h]),
            (&r.output_head, vec![m.draft_vocab_size, h]),
            (&r.fc, vec![h, enc]),
            (&r.output_norm, vec![h]),
            (&l.attn_norm, vec![h]),
            (&l.attn_norm_2, vec![h]),
            (&l.attn_q, vec![q, attn]),
            (&l.attn_k, vec![kv, attn]),
            (&l.attn_v, vec![kv, attn]),
            (&l.attn_output, vec![h, q]),
            (&l.ffn_norm, vec![h]),
            (&l.ffn_gate, vec![m.ffn_size, h]),
            (&l.ffn_up, vec![m.ffn_size, h]),
            (&l.ffn_down, vec![h, m.ffn_size]),
        ] {
            weight_shape(family, binding, &shape)?;
        }
        if let Some(norm) = &r.enc_output_norm {
            weight_shape(family, norm, &[enc])?;
        }
        Ok(Self { metadata, roles })
    }

    fn encoder_bindings(&self) -> Vec<TensorBinding> {
        let mut out = vec![self.roles.fc.clone()];
        out.extend(self.roles.enc_output_norm.iter().cloned());
        out
    }

    fn decoder_bindings(&self) -> Vec<TensorBinding> {
        let r = &self.roles;
        let l = &r.layer;
        let mut by_name = BTreeMap::new();
        for b in [
            &r.token_embd,
            &r.output_head,
            &r.output_norm,
            &l.attn_norm,
            &l.attn_norm_2,
            &l.attn_q,
            &l.attn_k,
            &l.attn_v,
            &l.attn_output,
            &l.ffn_norm,
            &l.ffn_gate,
            &l.ffn_up,
            &l.ffn_down,
        ] {
            by_name.entry(&b.name).or_insert(b);
        }
        by_name.into_values().cloned().collect()
    }
}

pub struct BuiltEagle3Models {
    pub encoder_graph: Graph,
    pub encoder_bindings: Vec<TensorBinding>,
    pub decoder_graph: Graph,
    pub decoder_bindings: Vec<TensorBinding>,
    pub metadata: Eagle3Metadata,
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
    let cos = op.onnx("Unsqueeze", &[(&cos).into(), Input::Ints(&[2])], &[])?;
    let sin = op.onnx("Unsqueeze", &[(&sin).into(), Input::Ints(&[2])], &[])?;
    Ok((cos, sin))
}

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

fn build_encoder_graph(facts: &Eagle3Facts, limits: Limits) -> Result<Graph> {
    let m = &facts.metadata;
    let facts = &facts.roles;
    let enc_in = 3 * m.target_hidden_size;
    let mut graph = GraphBuilder::new(limits);
    let seq = graph.symbol("enc_tokens")?;
    let target_features = graph.input(
        "target_features",
        DataType::Float32,
        vec![1.into(), seq, enc_in.into()],
    )?;

    let mut op = graph.ops();
    let mut cur = target_features;
    if let Some(enc_norm_b) = &facts.enc_output_norm {
        let norm = RmsNorm::new(
            Parameter::new(enc_norm_b.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        cur = norm.forward(&mut op, cur)?;
    }
    let fc = Linear::new(Parameter::new(facts.fc.clone()), None, DataType::Float32)?;
    let g_embd = fc.forward(&mut op, cur)?;
    graph.output("g_embeddings", &g_embd)?;
    graph.finish()
}

fn build_decoder_graph(facts: &Eagle3Facts, limits: Limits) -> Result<Graph> {
    let m = &facts.metadata;
    let facts = &facts.roles;
    let q_width = (m.num_heads * m.head_dim) as i64;
    let kq_scale = 1.0f32 / (m.head_dim as f32).sqrt();

    let mut graph = GraphBuilder::new(limits);
    let seq = graph.symbol("dec_tokens")?;
    let ctx_seq = graph.symbol("ctx_tokens")?;
    let total_seq = graph.symbol("total_tokens")?;
    let input_ids = graph.input("input_ids", DataType::Int64, vec![1.into(), seq])?;
    let g_in = graph.input(
        "g_embeddings",
        DataType::Float32,
        vec![1.into(), seq, m.hidden_size.into()],
    )?;
    let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), seq])?;
    let attn_mask = graph.input(
        "attention_mask",
        DataType::Float32,
        vec![1.into(), 1.into(), seq, total_seq],
    )?;
    let ctx_k = graph.input(
        "ctx_k",
        DataType::Float32,
        vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
    )?;
    let ctx_v = graph.input(
        "ctx_v",
        DataType::Float32,
        vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
    )?;

    let mut op = graph.ops();
    let (cos, sin) = build_rope_cos_sin(&mut op, &positions, m.rope_dim, m.rope_base)?;

    let embd_param = Parameter::new(facts.token_embd.clone());
    let inp_embd = read_parameter_rows(&mut op, &embd_param, &input_ids, DataType::Float32)?;

    let layer = &facts.layer;
    let attn_norm = RmsNorm::new(
        Parameter::new(layer.attn_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let attn_norm_2 = RmsNorm::new(
        Parameter::new(layer.attn_norm_2.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let embd_norm = attn_norm.forward(&mut op, inp_embd)?;
    let g_norm = attn_norm_2.forward(&mut op, g_in.clone())?;
    let residual_sa = if m.norm_before_residual {
        g_norm.clone()
    } else {
        g_in
    };
    let concat = op.onnx(
        "Concat",
        &[(&embd_norm).into(), (&g_norm).into()],
        &[("axis", Attribute::Int(-1))],
    )?;

    let wq = Linear::new(
        Parameter::new(layer.attn_q.clone()),
        None,
        DataType::Float32,
    )?;
    let wk = Linear::new(
        Parameter::new(layer.attn_k.clone()),
        None,
        DataType::Float32,
    )?;
    let wv = Linear::new(
        Parameter::new(layer.attn_v.clone()),
        None,
        DataType::Float32,
    )?;
    let wo = Linear::new(
        Parameter::new(layer.attn_output.clone()),
        None,
        DataType::Float32,
    )?;
    let q = wq.forward(&mut op, concat.clone())?;
    let k = wk.forward(&mut op, concat.clone())?;
    let v = wv.forward(&mut op, concat)?;
    let q = op.reshape_to(&q, &[0, 0, m.num_heads as i64, m.head_dim as i64])?;
    let k = op.reshape_to(&k, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
    let v = op.reshape_to(&v, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
    let q = apply_rope(&mut op, &q, &cos, &sin, m.head_dim, m.rope_dim)?;
    let k = apply_rope(&mut op, &k, &cos, &sin, m.head_dim, m.rope_dim)?;

    let q = op.onnx(
        "Transpose",
        &[(&q).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    )?;
    let k_cur = op.onnx(
        "Transpose",
        &[(&k).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    )?;
    let v_cur = op.onnx(
        "Transpose",
        &[(&v).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    )?;

    let k_all = op.onnx(
        "Concat",
        &[(&ctx_k).into(), (&k_cur).into()],
        &[("axis", Attribute::Int(2))],
    )?;
    let v_all = op.onnx(
        "Concat",
        &[(&ctx_v).into(), (&v_cur).into()],
        &[("axis", Attribute::Int(2))],
    )?;

    let context = op.onnx(
        "Attention",
        &[
            (&q).into(),
            (&k_all).into(),
            (&v_all).into(),
            (&attn_mask).into(),
        ],
        &[("scale", Attribute::Float(kq_scale))],
    )?;
    let context = op.onnx(
        "Transpose",
        &[(&context).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    )?;
    let context = op.reshape_to(&context, &[0, 0, q_width])?;
    let attn_out = wo.forward(&mut op, context)?;
    let ffn_inp = op.add(&attn_out, &residual_sa)?;

    let ffn_norm = RmsNorm::new(
        Parameter::new(layer.ffn_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let h = ffn_norm.forward(&mut op, ffn_inp.clone())?;
    let w_gate = Linear::new(
        Parameter::new(layer.ffn_gate.clone()),
        None,
        DataType::Float32,
    )?;
    let w_up = Linear::new(
        Parameter::new(layer.ffn_up.clone()),
        None,
        DataType::Float32,
    )?;
    let w_down = Linear::new(
        Parameter::new(layer.ffn_down.clone()),
        None,
        DataType::Float32,
    )?;
    let gate_act = w_gate.forward(&mut op, h.clone())?;
    let up_act = w_up.forward(&mut op, h)?;
    let gated = Activation::Silu.gated(&mut op, gate_act, up_act)?;
    let ffn_out = w_down.forward(&mut op, gated)?;
    let prenorm = op.add(&ffn_out, &ffn_inp)?;

    // Project only the final row (`seq - 1`) to logits and select greedy ArgMax.
    let last_idx = op.onnx("Identity", &[Input::Ints(&[-1])], &[])?;
    let last_prenorm = op.onnx(
        "Gather",
        &[(&prenorm).into(), (&last_idx).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let out_norm = RmsNorm::new(
        Parameter::new(facts.output_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let normed = out_norm.forward(&mut op, last_prenorm)?;
    let lm_head = Linear::new(
        Parameter::new(facts.output_head.clone()),
        None,
        DataType::Float32,
    )?;
    let logits = lm_head.forward(&mut op, normed)?;
    let top1_out = op.onnx_multi(
        "TopK",
        2,
        &[(&logits).into(), Input::Ints(&[1])],
        &[("axis", Attribute::Int(-1))],
    )?;
    let top1_id = top1_out[1].clone();

    graph.output("prenorm", &prenorm)?;
    graph.output("present_k", &k_cur)?;
    graph.output("present_v", &v_cur)?;
    graph.output("top1_id", &top1_id)?;
    graph.finish()
}

pub fn build_eagle3_models(facts: &Eagle3Facts, limits: Limits) -> Result<BuiltEagle3Models> {
    let encoder_graph = build_encoder_graph(facts, limits)?;
    let decoder_graph = build_decoder_graph(facts, limits)?;
    Ok(BuiltEagle3Models {
        encoder_graph,
        encoder_bindings: facts.encoder_bindings(),
        decoder_graph,
        decoder_bindings: facts.decoder_bindings(),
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
    fn builds_eagle3_encoder_and_decoder_graphs() {
        let metadata = Eagle3Metadata {
            hidden_size: 32,
            target_hidden_size: 32,
            ffn_size: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            rope_base: 1_000_000.0,
            rms_epsilon: 1e-6,
            norm_before_residual: true,
            target_vocab_size: 128,
            draft_vocab_size: 64,
            target_layers: [20, 28, 36],
        };
        let roles = Eagle3Roles {
            token_embd: b_f32("token_embd.weight", &[128, 32]),
            output_head: b_f32("output.weight", &[64, 32]),
            fc: b_f32("fc.weight", &[32, 96]),
            enc_output_norm: Some(b_f32("enc.output_norm.weight", &[96])),
            output_norm: b_f32("output_norm.weight", &[32]),
            layer: Eagle3LayerRoles {
                attn_norm: b_f32("blk.0.attn_norm.weight", &[32]),
                attn_norm_2: b_f32("blk.0.attn_norm_2.weight", &[32]),
                attn_q: b_f32("blk.0.attn_q.weight", &[32, 64]),
                attn_k: b_f32("blk.0.attn_k.weight", &[16, 64]),
                attn_v: b_f32("blk.0.attn_v.weight", &[16, 64]),
                attn_output: b_f32("blk.0.attn_output.weight", &[32, 32]),
                ffn_norm: b_f32("blk.0.ffn_norm.weight", &[32]),
                ffn_gate: b_f32("blk.0.ffn_gate.weight", &[64, 32]),
                ffn_up: b_f32("blk.0.ffn_up.weight", &[64, 32]),
                ffn_down: b_f32("blk.0.ffn_down.weight", &[32, 64]),
            },
        };
        let mut bad = roles.clone();
        bad.layer.attn_q = b_f32("bad_query", &[64, 32]);
        let err = Eagle3Facts::new(metadata.clone(), bad).unwrap_err();
        assert!(err.to_string().contains("bad_query"));
        let facts = Eagle3Facts::new(metadata, roles).unwrap();
        let limits = Limits {
            max_nodes: 2048,
            max_inline_bytes: 1 << 20,
        };
        let built = build_eagle3_models(&facts, limits).unwrap();
        assert_eq!(built.encoder_graph.inputs().len(), 1);
        assert_eq!(built.encoder_graph.outputs().len(), 1);
        assert_eq!(built.decoder_graph.inputs().len(), 6);
        assert_eq!(built.decoder_graph.outputs().len(), 4);
        assert!(
            built
                .decoder_graph
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention")
        );
        assert!(
            built
                .decoder_graph
                .nodes()
                .values()
                .any(|n| n.op_type == "TopK")
        );
    }
}
