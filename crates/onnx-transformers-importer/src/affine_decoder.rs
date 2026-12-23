use crate::{DecoderDefinition, HEAD, Roles, resolver::PreparedDecoder};
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseModelExtensions, DenseWeights, EmbeddingNormalization,
        FeedForwardWeights, FinishDefinition, LayerAttentionExtensions, NormalizationKind,
        NormalizationWeights, PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind,
        RotaryFactors, RotaryLayout,
    },
    nn::Activation,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const GPT_TOKEN_EMBEDDING: &str = "wte.weight";

pub(super) enum Position {
    Learned { weight: &'static str },
    AdjacentRotary { width: usize },
}

pub(super) const GPT_LEARNED_POSITION: Position = Position::Learned {
    weight: "wpe.weight",
};

pub(super) enum NormPlacement {
    PreResidual,
    PostResidual,
}

pub(super) struct DecoderRoleLayout {
    pub namespace: &'static str,
    pub layer_root: &'static str,
    pub attention_norm: &'static str,
    pub ffn_norm: &'static str,
    pub position_ids: Option<&'static str>,
    pub embedding_norm_after_position: Option<&'static str>,
    pub head_weight: &'static str,
}

pub(super) const GPT_ROLES: DecoderRoleLayout = DecoderRoleLayout {
    namespace: "transformer",
    layer_root: "h",
    attention_norm: "ln_1",
    ffn_norm: "ln_2",
    position_ids: None,
    embedding_norm_after_position: None,
    head_weight: HEAD,
};

pub(super) enum HeadBias {
    Required(&'static str),
    TieWithEmbedding {
        parameter: &'static str,
        alias: &'static str,
    },
}

impl HeadBias {
    fn bind(
        &self,
        roles: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        tied: bool,
        vocab: usize,
    ) -> Result<String> {
        match *self {
            Self::Required(name) => roles.take(name, &[vocab]),
            Self::TieWithEmbedding { parameter, alias } => {
                if !tied {
                    roles.omit(alias, &[vocab])?;
                    return roles.take(parameter, &[vocab]);
                }
                if !roles.source.contains_key(alias) {
                    return roles.take(parameter, &[vocab]);
                }
                if roles.source.contains_key(parameter) {
                    roles.omit(parameter, &[vocab])?;
                    ensure!(
                        source.tensor_bytes(parameter) == source.tensor_bytes(alias),
                        "tied decoder bias keys {parameter:?} and {alias:?} differ; restore their original identical tensor bytes"
                    );
                }
                roles.take(alias, &[vocab])
            }
        }
    }
}

pub(super) struct AffineDecoder {
    pub family: &'static str,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub layers: usize,
    pub positions: usize,
    pub vocab: usize,
    pub inner: usize,
    pub epsilon: f32,
    pub activation: Activation,
    pub tied: bool,
    pub head_bias: Option<HeadBias>,
    pub roles: DecoderRoleLayout,
    pub token_embedding: &'static str,
    pub position: Position,
    pub norm_placement: NormPlacement,
    pub residual: ResidualKind,
    pub attention_scale: Option<f32>,
}

pub(super) struct Projections {
    pub qkv: QkvWeights,
    pub output: LinearWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub window: Option<usize>,
}

impl AffineDecoder {
    pub(super) fn prepare_conv1d(self, dtype: Option<DataType>) -> Result<PreparedDecoder> {
        let hidden = self.hidden;
        let qkv = hidden
            .checked_mul(3)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{} 3*n_embd exceeds ONNX Int64; restore the original QKV dimensions",
                    self.family
                )
            })?;
        Ok(Box::new(move |source| {
            let mut input_major_projections = BTreeSet::new();
            let mut conv1d =
                |roles: &mut Roles<'_>, stem: &str, input, output| -> Result<LinearWeights> {
                    let weight = roles.take(&format!("{stem}.weight"), &[input, output])?;
                    input_major_projections.insert(weight.clone());
                    Ok(LinearWeights {
                        weight,
                        bias: Some(roles.take(&format!("{stem}.bias"), &[output])?),
                        scale: None,
                    })
                };
            let mut definition = self.bind(dtype, source, |roles, stem, _| {
                omit_legacy_attention_buffers(roles, &format!("{stem}.attn"), self.positions)?;
                Ok(Projections {
                    qkv: QkvWeights::Fused {
                        projection: conv1d(roles, &format!("{stem}.attn.c_attn"), hidden, qkv)?,
                        widths: [hidden; 3],
                        output_biases: None,
                    },
                    output: conv1d(roles, &format!("{stem}.attn.c_proj"), hidden, hidden)?,
                    up: conv1d(roles, &format!("{stem}.mlp.c_fc"), hidden, self.inner)?,
                    down: conv1d(roles, &format!("{stem}.mlp.c_proj"), self.inner, hidden)?,
                    window: None,
                })
            })?;
            definition.model_extensions.input_major_projections = input_major_projections;
            Ok(definition)
        }))
    }

    pub(super) fn bind(
        &self,
        dtype: Option<DataType>,
        source: &AdmittedSafeTensors,
        mut projections: impl FnMut(&mut Roles<'_>, &str, usize) -> Result<Projections>,
    ) -> Result<DecoderDefinition> {
        let family = self.family;
        ensure!(
            source.tensors().count() <= 16_384,
            "{family} checkpoint exceeds the 16384-tensor limit; select a supported model"
        );
        let bare = self.token_embedding;
        let prefixed = format!("{}.{bare}", self.roles.namespace);
        let prefix = match (
            source.tensor_bytes(&prefixed).is_some(),
            source.tensor_bytes(bare).is_some(),
        ) {
            (true, false) => Some(self.roles.namespace),
            (false, true) => None,
            _ => anyhow::bail!(
                "{family} must contain exactly one of {prefixed:?} or {bare:?}; restore the original checkpoint namespace"
            ),
        };
        let hidden = self.hidden;
        let vocab = self.vocab;
        let qualify = |name: &str| {
            prefix.map_or_else(|| name.to_owned(), |prefix| format!("{prefix}.{name}"))
        };
        let embedding_key = qualify(bare);
        let mut roles = Roles::new(source, &embedding_key, dtype)?;
        let embedding = roles.take(&embedding_key, &[vocab, hidden])?;
        if let Some(position_ids) = self.roles.position_ids {
            roles.omit_position_ids(source, &qualify(position_ids), self.positions)?;
        }
        let embedding_norm = self
            .roles
            .embedding_norm_after_position
            .map(|stem| {
                roles
                    .affine_layer_norm(&qualify(stem), hidden)
                    .map(EmbeddingNormalization::WeightsAfterPosition)
            })
            .transpose()?;
        let (position, rotary_width) = match self.position {
            Position::Learned { weight } => (
                PositionEncoding::LearnedAbsolute {
                    embedding: roles.take(&qualify(weight), &[self.positions, hidden])?,
                    index_offset: 0,
                },
                None,
            ),
            Position::AdjacentRotary { width } => (
                PositionEncoding::Rotary {
                    base: 10_000.,
                    scale: 1.,
                    layout: RotaryLayout::AdjacentPairs,
                    factors: RotaryFactors::None,
                    cos_sin_scale: 1.,
                },
                Some(width),
            ),
        };
        let head_key = self.roles.head_weight;
        let head = if self.tied {
            if roles.source.contains_key(head_key) {
                roles.omit(head_key, &[vocab, hidden])?;
                ensure!(
                    source.tensor_bytes(head_key) == source.tensor_bytes(&embedding_key),
                    "{family} tied {head_key} differs from {embedding_key}; restore the original tied checkpoint"
                );
            }
            embedding.clone()
        } else {
            roles.take(head_key, &[vocab, hidden])?
        };
        let head_bias = self
            .head_bias
            .as_ref()
            .map(|bias| bias.bind(&mut roles, source, self.tied, vocab))
            .transpose()?;
        let head_width = hidden / self.heads;
        let pre_norm = matches!(self.norm_placement, NormPlacement::PreResidual);
        ensure!(
            pre_norm || self.residual == ResidualKind::Sequential,
            "{family} post-residual normalization requires sequential attention and feed-forward residuals"
        );
        let mut attention_extensions = BTreeMap::new();
        let mut layers = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let stem = qualify(&format!("{}.{i}", self.roles.layer_root));
            let Projections {
                qkv,
                output,
                up,
                down,
                window,
            } = projections(&mut roles, &stem, i)?;
            let ln_1 = roles
                .affine_layer_norm(&format!("{stem}.{}", self.roles.attention_norm), hidden)?;
            let ln_2 = (self.residual != ResidualKind::ParallelSharedNorm)
                .then(|| {
                    roles.affine_layer_norm(&format!("{stem}.{}", self.roles.ffn_norm), hidden)
                })
                .transpose()?;
            let (attention_norm, ffn_norm) = if pre_norm {
                (Some(ln_1), ln_2)
            } else {
                attention_extensions.insert(
                    i,
                    LayerAttentionExtensions {
                        attention_residual_norm: Some(ln_1),
                        loop_post_norm: ln_2,
                        ..Default::default()
                    },
                );
                (None, None)
            };
            layers.push(DenseLayerDefinition {
                residual: self.residual,
                attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: attention_norm,
                    post_norm: None,
                    qkv,
                    output,
                    query_key_norm: QueryKeyNorm::None,
                    mask: CausalMaskPolicy::AppendOrder { window },
                    query_heads: self.heads,
                    kv_heads: self.kv_heads,
                    rotary_width,
                    declared_key_width: Some(head_width),
                    declared_value_width: Some(head_width),
                })),
                finish: FinishDefinition::FeedForward {
                    weights: Box::new(FeedForwardWeights::Plain { up, down }),
                    norm: ffn_norm,
                    post_norm: None,
                    declared_width: Some(self.inner),
                },
            });
        }
        let output_norm = if pre_norm {
            roles.affine_layer_norm(&qualify("ln_f"), hidden)?
        } else {
            NormalizationWeights::Identity
        };
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected {family} tensor {name:?}; restore the original causal decoder layout"
            );
        }
        Ok(DecoderDefinition {
            model: DenseDefinition {
                attention_softcap: None,
                final_softcap: None,
                normalization: NormalizationKind::Layer,
                embedding_gain: 1.,
                residual_gain: 1.,
                logits_gain: 1.,
                activation: self.activation,
                hidden,
                max_sequence_length: self.positions,
                declared_input_vocab: Some(vocab),
                epsilon: self.epsilon,
                position,
                attention_scale: self.attention_scale,
                weights: DenseWeights {
                    embedding,
                    output_norm,
                    output: LinearWeights {
                        weight: head,
                        bias: head_bias,
                        scale: None,
                    },
                },
                layers,
                tensors: roles.bindings,
            },
            attention_extensions,
            model_extensions: DenseModelExtensions {
                embedding_norm,
                ..Default::default()
            },
        })
    }
}

pub(super) fn omit_legacy_attention_buffers(
    roles: &mut Roles<'_>,
    stem: &str,
    context: usize,
) -> Result<()> {
    // Both families construct the causal mask now; these serialized buffers are no longer read.
    let mask = format!("{stem}.bias");
    if let Some(tensor) = roles.source.remove(mask.as_str()) {
        ensure!(
            tensor.shape == [1, 1, context, context]
                && matches!(
                    tensor.dtype,
                    DataType::Bool | DataType::Uint8 | DataType::Float32
                ),
            "legacy {mask} must be Bool, UInt8, or Float32 [1, 1, {context}, {context}]; restore the original causal buffer"
        );
    }
    let masked = format!("{stem}.masked_bias");
    if let Some(tensor) = roles.source.remove(masked.as_str()) {
        ensure!(
            (tensor.shape.is_empty() || tensor.shape == [1])
                && matches!(
                    tensor.dtype,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32
                ),
            "legacy {masked} must be a scalar floating buffer; restore the original mask metadata"
        );
    }
    Ok(())
}
