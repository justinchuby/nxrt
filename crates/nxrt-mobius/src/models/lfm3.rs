//! Dense, contiguous causal LFM3 text: gated short convolution and gated
//! full/local attention. Local KV retains only its declared attention window.
use super::{
    decoder::{BuiltModel, TaskOptions, head_major_decoder_abi},
    dense::{self, CausalAttentionMask, CausalAttentionOptions, KvValues, Rotary},
    embedding::TokenEmbedding,
    state_ports::{PortMode, group, port},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{
        CausalDepthwiseConv, GatedMlp, Linear, Projection3, ProjectionValues, RmsNorm,
        SlidingWindowMask, split_last,
    },
    state::{ConvHistory, StateNames},
};
use nxrt_ir::DataType;
use nxrt_metadata::{LoopStatePair, SequenceInputKind, StatePortRole};
use std::collections::BTreeSet;

pub struct Attention {
    pub qkv: Projection3,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rotary: Rotary,
    pub gate: Option<Linear>,
    pub out: Linear,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub window: Option<SlidingWindowMask>,
}

impl Attention {
    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        positions: &Value,
    ) -> Result<ProjectionValues> {
        let p = self.qkv.forward(op, x.clone())?;
        let mut normalize = |v: Value, heads: usize, norm: &RmsNorm| {
            let v = op.reshape_to(&v, &[0, 0, heads as i64, self.head_width as i64])?;
            let v = norm.forward(op, v)?;
            op.reshape_to(&v, &[0, 0, -1])
        };
        let q = normalize(p.query, self.heads, &self.q_norm)?;
        let k = normalize(p.key, self.kv_heads, &self.k_norm)?;
        let (cos, sin) = self.rotary.phases(op, positions)?;
        let q = self.rotary.rotate(op, &q, &cos, &sin, self.heads)?;
        let k = self.rotary.rotate(op, &k, &cos, &sin, self.kv_heads)?;
        Ok(ProjectionValues {
            query: q,
            key: k,
            value: p.value,
        })
    }

    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let p = self.project(op, &x, positions)?;
        let (context, mut cache) = dense::causal_attention(
            op,
            p.query,
            p.key,
            p.value,
            cache,
            CausalAttentionOptions {
                query_heads: self.heads,
                kv_heads: self.kv_heads,
                scale: None,
                softcap: None,
                sinks: None,
                mask: CausalAttentionMask::AppendOrder {
                    mask: None,
                    window: self.window.as_ref(),
                },
            },
        )?;
        if let Some(window) = &self.window {
            cache.key = window.retain_cache(op, &cache.key)?;
            cache.value = window.retain_cache(op, &cache.value)?;
        }
        Ok((self.finish(op, x, context)?, cache))
    }

    pub(crate) fn forward_fixed(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
        write_start: &Value,
        fixed_mask: &Value,
        cache: &crate::state::KvCache,
    ) -> Result<(Value, crate::state::KvCache)> {
        let p = self.project(op, &x, positions)?;
        let (ctx, cache) = super::fixed_attention::Geometry {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_width: self.head_width,
        }
        .forward_state(op, p, write_start, fixed_mask, cache)?;
        Ok((self.finish(op, x, ctx)?, cache))
    }

    pub(crate) fn forward_bidirectional(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
    ) -> Result<Value> {
        let p = self.project(op, &x, positions)?;
        let context = op.onnx(
            "Attention",
            &[(&p.query).into(), (&p.key).into(), (&p.value).into()],
            &[
                ("is_causal", nxrt_ir::Attribute::Int(0)),
                ("q_num_heads", nxrt_ir::Attribute::Int(self.heads as i64)),
                (
                    "kv_num_heads",
                    nxrt_ir::Attribute::Int(self.kv_heads as i64),
                ),
            ],
        )?;
        self.finish(op, x, context)
    }

    fn finish(&self, op: &mut OpBuilder<'_>, x: Value, context: Value) -> Result<Value> {
        let context = match &self.gate {
            Some(gate) => {
                let gate = gate.forward(op, x)?;
                let gate = op.unary("Sigmoid", &gate)?;
                let gate = op.onnx("Unsqueeze", &[(&gate).into(), Input::Ints(&[-1])], &[])?;
                let context =
                    op.reshape_to(&context, &[0, 0, self.heads as i64, self.head_width as i64])?;
                let gated = op.mul(&context, &gate)?;
                op.reshape_to(&gated, &[0, 0, -1])?
            }
            None => context,
        };
        self.out.forward(op, context)
    }
}

pub struct ShortConv {
    pub input: Linear,
    pub conv: CausalDepthwiseConv,
    pub out: Linear,
}

impl ShortConv {
    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        past: &ConvHistory,
        hidden: usize,
    ) -> Result<(Value, ConvHistory)> {
        let bcx = self.input.forward(op, x)?;
        let pieces = split_last(op, &bcx, &[hidden; 3])?;
        let bx = op.mul(&pieces[0], &pieces[2])?;
        let bx = op.transpose(&bx, &[0, 2, 1])?;
        let (output, present) = self.conv.forward_with_history(op, &bx, past)?;
        let conv = op.transpose(&output, &[0, 2, 1])?;
        let gated = op.mul(&pieces[1], &conv)?;
        Ok((self.out.forward(op, gated)?, present))
    }
}

pub enum Mixer {
    Attention(Box<Attention>),
    ShortConv(ShortConv),
}

pub struct Layer {
    pub pre_mixer: RmsNorm,
    pub pre_ffn: RmsNorm,
    pub sandwich: Option<(RmsNorm, RmsNorm)>,
    pub mixer: Mixer,
    pub ffn: GatedMlp,
}

pub struct Lfm3Definition {
    pub hidden: usize,
    pub context: usize,
    pub vocab: usize,
    pub embedding: Parameter,
    pub output: Linear,
    pub final_norm: RmsNorm,
    pub layers: Vec<Layer>,
    pub rotary_factors: TensorBinding,
    pub sources: Vec<TensorBinding>,
}

pub struct Lfm3(Lfm3Definition);

enum BoundMixer<'a> {
    Attention(&'a Attention, KvValues),
    IndexedAttention(&'a Attention, crate::state::KvCache),
    ShortConv(&'a ShortConv, ConvHistory),
}

enum LayerState {
    Indexed {
        input: crate::state::KvCache,
        next: crate::state::KvCache,
    },
    Conv {
        input: ConvHistory,
        next: ConvHistory,
    },
    Legacy(Vec<Value>),
}

enum CacheProfile {
    Standard,
    PreferFixed,
    FixedWithResiduals,
}

impl Lfm3 {
    pub fn new(definition: Lfm3Definition) -> Result<Self> {
        let d = &definition;
        if d.hidden == 0
            || d.context == 0
            || d.vocab == 0
            || d.layers.is_empty()
            || d.embedding.binding().logical_shape != [d.vocab, d.hidden]
            || d.output.input_width() != d.hidden
            || d.output.output_width() != d.vocab
        {
            return Err(crate::MobiusError::InvalidArgument(
                "LFM3 requires positive context and a nonempty trunk with matching embedding and output dimensions".into(),
            ));
        }
        d.embedding.validate_geometry()?;
        for (i, layer) in d.layers.iter().enumerate() {
            let compatible = match &layer.mixer {
                Mixer::Attention(a) => {
                    a.heads > 0
                        && a.kv_heads > 0
                        && a.heads.is_multiple_of(a.kv_heads)
                        && a.head_width > 0
                        && a.head_width.checked_mul(a.heads) == Some(a.out.input_width())
                        && a.out.output_width() == d.hidden
                }
                Mixer::ShortConv(c) => {
                    c.input.input_width() == d.hidden
                        && d.hidden.checked_mul(3) == Some(c.input.output_width())
                        && c.out.input_width() == d.hidden
                        && c.out.output_width() == d.hidden
                }
            };
            if !compatible {
                return Err(crate::MobiusError::InvalidArgument(format!(
                    "LFM3 layer {i} has incompatible attention or short-convolution dimensions; match the trunk definition"
                )));
            }
        }
        Ok(Self(definition))
    }

    pub fn source_context(&self) -> usize {
        self.0.context
    }

    pub fn rotary_factors(&self) -> &TensorBinding {
        &self.0.rotary_factors
    }

    pub fn build_with_logits_indices(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices: Option<&str>,
        prefer_fixed: bool,
    ) -> Result<BuiltModel> {
        self.build_profile(
            task,
            limits,
            logits_indices,
            if prefer_fixed {
                CacheProfile::PreferFixed
            } else {
                CacheProfile::Standard
            },
        )
        .map(|(model, _)| model)
    }

    /// Build fixed-capacity attention, returning graph-local post-block residuals.
    pub fn build_fixed_with_residuals(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices: Option<&str>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_profile(
            task,
            limits,
            logits_indices,
            CacheProfile::FixedWithResiduals,
        )
    }

    fn build_profile(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        profile: CacheProfile,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        let context = task.effective_context(self.0.context);
        let fixed_kv = !matches!(profile, CacheProfile::Standard)
            && (1..=131_072).contains(&context)
            && self
                .0
                .layers
                .iter()
                .any(|l| matches!(&l.mixer, Mixer::Attention(_)));
        if matches!(profile, CacheProfile::FixedWithResiduals) && !fixed_kv {
            return Err(crate::MobiusError::InvalidArgument(format!(
                "fixed KV requires an attention layer and context in 1..=131072, got context {context}. Reduce the context or use the standard cache profile"
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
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
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let mut groups = Vec::new();
        let mut mixers = Vec::new();
        for (i, layer) in self.0.layers.iter().enumerate() {
            let (mixer, state_group) = match &layer.mixer {
                Mixer::Attention(m) if fixed_kv => {
                    use std::num::NonZeroUsize;
                    let nonzero = |n, role| {
                        NonZeroUsize::new(n).ok_or_else(|| {
                            crate::MobiusError::InvalidArgument(format!(
                                "LFM3 layer {i} fixed KV requires positive {role}; got {n}"
                            ))
                        })
                    };
                    let cache = graph.indexed_kv_input(
                        &format!("lfm3.{i}.kv"),
                        i,
                        crate::state::KvSpec {
                            batch: 1.into(),
                            heads: nonzero(m.kv_heads, "KV heads")?,
                            key_width: nonzero(m.head_width, "head width")?,
                            value_width: nonzero(m.head_width, "head width")?,
                            capacity: nonzero(context, "context capacity")?,
                        },
                        nxrt_metadata::StateAliasing::Permitted,
                    )?;
                    (BoundMixer::IndexedAttention(m, cache), None)
                }
                Mixer::Attention(m) => {
                    let shape = [1, m.kv_heads as i64, 0, m.head_width as i64];
                    let mode = |role| match &m.window {
                        Some(window) => PortMode::LocalKv {
                            role,
                            max: window.width().min(context),
                        },
                        None => PortMode::Append { max: context, role },
                    };
                    let (key, k) = port(
                        &mut graph,
                        i,
                        "key",
                        &shape,
                        DataType::Float32,
                        mode(StatePortRole::Key),
                    )?;
                    let (value, v) = port(
                        &mut graph,
                        i,
                        "value",
                        &shape,
                        DataType::Float32,
                        mode(StatePortRole::Value),
                    )?;
                    (
                        BoundMixer::Attention(m, KvValues { key, value }),
                        Some(group(
                            format!("lfm3.{i}.kv"),
                            vec![k, v],
                            m.window.is_none(),
                        )),
                    )
                }
                Mixer::ShortConv(m) => {
                    let past = m.conv.declare_history(
                        &mut graph,
                        StateNames {
                            group: &format!("lfm3.{i}.shortconv"),
                            input: &format!("past_state.{i}.shortconv"),
                            output: &format!("present_state.{i}.shortconv"),
                        },
                        1.into(),
                        Some(i),
                    )?;
                    (BoundMixer::ShortConv(m, past), None)
                }
            };
            groups.push(state_group);
            mixers.push(mixer);
        }
        let mut op = graph.ops();
        let fixed_kv_ctx = if fixed_kv {
            let super::fixed_attention::Positions {
                write_start,
                cache_pos,
                q_pos,
                causal_mask,
            } = super::fixed_attention::Positions::new(&mut op, &positions, context)?;
            let mut window_masks = std::collections::BTreeMap::new();
            for layer in &self.0.layers {
                if let Mixer::Attention(m) = &layer.mixer
                    && let Some(window) = &m.window
                {
                    let w = window.width();
                    if let std::collections::btree_map::Entry::Vacant(e) = window_masks.entry(w) {
                        let lo = op.onnx("Sub", &[(&q_pos).into(), Input::I64(w as i64)], &[])?;
                        let in_win =
                            op.onnx("Greater", &[(&cache_pos).into(), (&lo).into()], &[])?;
                        let wmask =
                            op.onnx("And", &[(&causal_mask).into(), (&in_win).into()], &[])?;
                        e.insert(wmask);
                    }
                }
            }
            Some((write_start, causal_mask, window_masks))
        } else {
            None
        };
        let mut hidden = match task.sequence_source {
            SequenceInputKind::TokenIds => op.with_scope("model/embed_tokens", |op| {
                TokenEmbedding::new(self.0.embedding.clone())?.forward(op, input)
            })?,
            SequenceInputKind::InputsEmbeds => input,
        };
        let mut presents = Vec::new();
        let mut edges = Vec::new();
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, (layer, mixer)) in
                self.0.layers.iter().zip(mixers).enumerate()
            {
                let (next_hidden, states) = op.with_scope(format!("layers.{layer_idx}"), |op| {
                    let x = op.with_scope("input_layernorm", |op| {
                        layer.pre_mixer.forward(op, hidden.clone())
                    })?;
                    let (mut y, states) = match mixer {
                        BoundMixer::Attention(m, past) => {
                            let (y, cache) = op.with_scope("self_attn", |op| m.forward(op, x, &positions, past))?;
                            (y, LayerState::Legacy(vec![cache.key, cache.value]))
                        }
                        BoundMixer::IndexedAttention(m, past) => {
                            let (write_start, causal_mask, window_masks) = fixed_kv_ctx.as_ref()
                                .ok_or_else(|| crate::MobiusError::InvalidArgument(format!("LFM3 layer {layer_idx} indexed KV is missing its positions; construct the fixed cache profile")))?;
                            let mask = match &m.window {
                                Some(window) => &window_masks[&window.width()],
                                None => causal_mask,
                            };
                            let (y, next) = op.with_scope("self_attn", |op| m.forward_fixed(op, x, &positions, write_start, mask, &past))?;
                            (y, LayerState::Indexed { input: past, next })
                        }
                        BoundMixer::ShortConv(m, past) => {
                            let (y, history) = op.with_scope("short_conv", |op| {
                                m.forward(op, x, &past, self.0.hidden)
                            })?;
                            (y, LayerState::Conv { input: past, next: history })
                        }
                    };
                    if let Some((post, _)) = &layer.sandwich {
                        y = op.with_scope("post_mixer_layernorm", |op| post.forward(op, y))?;
                    }
                    let mid = op.add(&hidden, &y)?;
                    let x = op.with_scope("post_attention_layernorm", |op| {
                        layer.pre_ffn.forward(op, mid.clone())
                    })?;
                    let mut y = op.with_scope("mlp", |op| layer.ffn.forward(op, x))?;
                    if let Some((_, post)) = &layer.sandwich {
                        y =
                            op.with_scope("post_feedforward_layernorm", |op| post.forward(op, y))?;
                    }
                    Ok((op.add(&mid, &y)?, states))
                })?;
                presents.push(states);
                hidden = next_hidden;
                if matches!(profile, CacheProfile::FixedWithResiduals) {
                    edges.push(hidden.clone());
                }
            }
            op.with_scope("norm", |op| self.0.final_norm.forward(op, hidden))
        })?;
        let logits = op.with_scope("lm_head", |op| {
            let logits_hidden = if let Some(indices) = &logits_indices {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", nxrt_ir::Attribute::Int(1))],
                )?
            } else {
                hidden.clone()
            };
            self.0.output.forward(op, logits_hidden)
        })?;
        let residuals = edges
            .iter()
            .map(|edge| graph.check(edge))
            .collect::<Result<Vec<_>>>()?;
        graph.output("logits", &logits)?;
        graph.output("last_hidden_state", &hidden)?;
        for (layer, (legacy, present)) in groups.iter().zip(presents).enumerate() {
            match (legacy, present) {
                (Some(group), LayerState::Legacy(presents))
                    if group.ports.len() == presents.len() =>
                {
                    for (port, present) in group.ports.iter().zip(presents) {
                        graph.output(&port.output, &present)?;
                    }
                }
                (None, LayerState::Indexed { input, next }) => graph.kv_output(&input, &next)?,
                (None, LayerState::Conv { input, next }) => {
                    graph.conv_history_output(&input, &next)?
                }
                _ => {
                    return Err(crate::MobiusError::InvalidArgument(format!(
                        "LFM3 layer {layer} state outputs do not match its declarations; keep the cache profile consistent with the mixer"
                    )));
                }
            }
        }
        let (graph, authored) = graph.finish_component()?.into_parts();
        let mut authored = authored.into_iter();
        let mut groups = groups.into_iter().enumerate().map(|(layer, legacy)| legacy.or_else(|| authored.next())
            .ok_or_else(|| crate::MobiusError::InvalidArgument(format!("LFM3 layer {layer} is missing its authored state declaration; finalize the matching component"))))
            .collect::<Result<Vec<_>>>()?;
        let names: BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for group in &mut groups {
            group.capabilities.cascade = names
                .iter()
                .filter(|n| **n != group.name)
                .cloned()
                .collect();
        }
        let (kv, recurrent): (Vec<_>, Vec<_>) = groups
            .iter()
            .flat_map(|g| &g.ports)
            .cloned()
            .partition(|p| p.role.is_some());
        let mut decoder = head_major_decoder_abi(task.sequence_source, &kv);
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.state_groups = groups;
        decoder.state_pairs = Some(
            recurrent
                .into_iter()
                .map(|p| LoopStatePair {
                    input: p.input,
                    output: p.output,
                })
                .collect(),
        );
        Ok((
            BuiltModel {
                graph,
                decoder,
                source_bindings: self.0.sources.clone(),
                input_embedding: self.0.embedding.binding().clone(),
                input_vocab: self.0.vocab,
                output_vocab: self.0.vocab,
                max_sequence_length: context,
            },
            residuals,
        ))
    }
}
