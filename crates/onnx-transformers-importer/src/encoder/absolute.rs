use crate::Roles;
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights},
        encoder::{
            EncoderDefinition, EncoderFfn, EncoderHead, EncoderLayerDefinition,
            EncoderNormPlacement, EncoderPooling, EncoderPosEncoding, EncoderQkNorm, NormSpec,
        },
    },
    nn::Activation,
};

/// Source roles for an absolute-position encoder with post-residual LayerNorm.
pub(super) struct LayerRoles {
    pub root: &'static str,
    pub query: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    pub attention_output: &'static str,
    pub attention_norm: &'static str,
    pub ffn_up: &'static str,
    pub ffn_down: &'static str,
    pub ffn_norm: &'static str,
}

pub(super) const BERT_LAYERS: LayerRoles = LayerRoles {
    root: "encoder.layer",
    query: "attention.self.query",
    key: "attention.self.key",
    value: "attention.self.value",
    attention_output: "attention.output.dense",
    attention_norm: "attention.output.LayerNorm",
    ffn_up: "intermediate.dense",
    ffn_down: "output.dense",
    ffn_norm: "output.LayerNorm",
};

pub(super) struct AbsoluteEncoder {
    pub namespace: &'static str,
    pub weight_prefix: &'static str,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub vocab: usize,
    pub positions: usize,
    pub context: usize,
    pub token_types: Option<usize>,
    pub epsilon: f32,
    pub activation: Activation,
}

impl AbsoluteEncoder {
    pub(super) fn definition(
        &self,
        set: &AdmittedSafeTensors,
        dtype: Option<DataType>,
        layer: &LayerRoles,
        bind_head: impl FnOnce(&mut Roles<'_>, &str, &str) -> Result<EncoderHead>,
    ) -> Result<EncoderDefinition> {
        const WORDS: &str = "embeddings.word_embeddings.weight";
        let prefixed_words = format!("{}.{WORDS}", self.weight_prefix);
        let bare = set.tensors().any(|(name, _)| name == WORDS);
        let prefixed = set.tensors().any(|(name, _)| name == prefixed_words);
        ensure!(
            bare != prefixed,
            "{} requires exactly one original embedding key ({WORDS} or {prefixed_words}); restore a single encoder namespace",
            self.namespace
        );
        let prefix = if prefixed { self.weight_prefix } else { "" };
        let key = |role: &str| qualified(prefix, role);
        let mut roles = Roles::new(set, &key(WORDS), dtype)?;
        let hidden = self.hidden;
        let heads = self.heads;
        let head_width = hidden / heads;
        let intermediate = self.intermediate;
        let embedding = roles.take(&key(WORDS), &[self.vocab, hidden])?;
        let token_types = self
            .token_types
            .map(|count| {
                roles.take(
                    &key("embeddings.token_type_embeddings.weight"),
                    &[count, hidden],
                )
            })
            .transpose()?;
        let position = roles.take(
            &key("embeddings.position_embeddings.weight"),
            &[self.positions, hidden],
        )?;
        let norm = |roles: &mut Roles<'_>, path: &str| -> Result<NormSpec> {
            Ok(NormSpec {
                kind: NormalizationKind::Layer,
                weight: roles.take(&format!("{path}.weight"), &[hidden])?,
                bias: Some(roles.take(&format!("{path}.bias"), &[hidden])?),
                epsilon: self.epsilon,
            })
        };
        let embedding_norm = norm(&mut roles, &key("embeddings.LayerNorm"))?;
        let mut layers = Vec::with_capacity(self.layers);
        for index in 0..self.layers {
            let path = |role: &str| key(&format!("{}.{index}.{role}", layer.root));
            layers.push(EncoderLayerDefinition {
                heads,
                kv_heads: heads,
                head_width,
                attention_scale: (head_width as f32).sqrt().recip(),
                qkv: QkvWeights::Separate {
                    query: roles.linear(&path(layer.query), hidden, hidden, true)?,
                    key: roles.linear(&path(layer.key), hidden, hidden, true)?,
                    value: roles.linear(&path(layer.value), hidden, hidden, true)?,
                },
                qk_norm: EncoderQkNorm::None,
                attn_out: roles.linear(&path(layer.attention_output), hidden, hidden, true)?,
                positional: EncoderPosEncoding::None,
                symmetric_window: None,
                attn_norm: None,
                attn_post_norm: Some(norm(&mut roles, &path(layer.attention_norm))?),
                attn_norm_2: None,
                ffn_norm: None,
                ffn_post_norm: Some(norm(&mut roles, &path(layer.ffn_norm))?),
                ffn_pre_dwconv: None,
                ffn: EncoderFfn::Plain {
                    up: roles.linear(&path(layer.ffn_up), intermediate, hidden, true)?,
                    down: roles.linear(&path(layer.ffn_down), hidden, intermediate, true)?,
                    activation: self.activation,
                },
                per_layer_embed: None,
            });
        }
        let head = bind_head(&mut roles, prefix, &embedding)?;
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected {} tensor {name:?}; restore the exact declared encoder and recognized task head",
                self.namespace
            );
        }
        Ok(EncoderDefinition {
            arch: self.namespace.into(),
            hidden,
            context: self.context,
            input_vocab: self.vocab,
            embedding,
            embedding_scale: 1.,
            token_embd_proj: None,
            token_types,
            position_embedding: Some(position),
            embedding_norm: Some(embedding_norm),
            norm_placement: EncoderNormPlacement::PostNorm,
            per_layer_input: None,
            layers,
            final_norm: None,
            head,
            pooling: EncoderPooling::None,
            t5_decoder: None,
            tensors: roles.bindings,
        })
    }
}

pub(super) fn hidden_states_head(hidden: usize) -> EncoderHead {
    EncoderHead::HiddenStates {
        projections: Vec::new(),
        output_dim: hidden,
    }
}

pub(super) fn qualified(prefix: &str, role: &str) -> String {
    if prefix.is_empty() {
        role.to_owned()
    } else {
        format!("{prefix}.{role}")
    }
}

pub(super) fn omit(roles: &mut Roles<'_>, name: &str, shape: &[usize]) -> Result<()> {
    if roles.source.contains_key(name) {
        let name = roles.take(name, shape)?;
        roles.bindings.remove(&name);
    }
    Ok(())
}
