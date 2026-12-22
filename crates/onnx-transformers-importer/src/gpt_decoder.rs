use crate::{DecoderDefinition, HEAD, Roles};
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseWeights, FeedForwardWeights, FinishDefinition,
        NormalizationKind, PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind, RotaryFactors,
        RotaryLayout,
    },
    nn::Activation,
};
use std::collections::BTreeMap;

pub(super) enum Position {
    Learned,
    AdjacentRotary { width: usize },
}

pub(super) struct GptDecoder {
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
    pub head_bias: bool,
    pub position: Position,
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

impl GptDecoder {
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
        let prefixed = "transformer.wte.weight";
        let bare = "wte.weight";
        let prefix = match (
            source.tensor_bytes(prefixed).is_some(),
            source.tensor_bytes(bare).is_some(),
        ) {
            (true, false) => "transformer.",
            (false, true) => "",
            _ => anyhow::bail!(
                "{family} must contain exactly one of {prefixed:?} or {bare:?}; restore the original checkpoint namespace"
            ),
        };
        let hidden = self.hidden;
        let vocab = self.vocab;
        let embedding_key = format!("{prefix}wte.weight");
        let mut roles = Roles::new(source, &embedding_key, dtype)?;
        let embedding = roles.take(&embedding_key, &[vocab, hidden])?;
        let (position, rotary_width) = match self.position {
            Position::Learned => (
                PositionEncoding::LearnedAbsolute {
                    embedding: roles
                        .take(&format!("{prefix}wpe.weight"), &[self.positions, hidden])?,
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
        let head = if self.tied {
            if roles.source.contains_key(HEAD) {
                roles.take(HEAD, &[vocab, hidden])?;
                ensure!(
                    source.tensor_bytes(HEAD) == source.tensor_bytes(&embedding_key),
                    "{family} tied {HEAD} differs from {embedding_key}; restore the original tied checkpoint"
                );
                roles.bindings.remove(HEAD);
            }
            embedding.clone()
        } else {
            roles.take(HEAD, &[vocab, hidden])?
        };
        let head_bias = self
            .head_bias
            .then(|| roles.take("lm_head.bias", &[vocab]))
            .transpose()?;
        let head_width = hidden / self.heads;
        let mut layers = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let stem = format!("{prefix}h.{i}");
            let Projections {
                qkv,
                output,
                up,
                down,
                window,
            } = projections(&mut roles, &stem, i)?;
            layers.push(DenseLayerDefinition {
                residual: self.residual,
                attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(roles.affine_layer_norm(&format!("{stem}.ln_1"), hidden)?),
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
                    norm: (self.residual != ResidualKind::ParallelSharedNorm)
                        .then(|| roles.affine_layer_norm(&format!("{stem}.ln_2"), hidden))
                        .transpose()?,
                    post_norm: None,
                    declared_width: Some(self.inner),
                },
            });
        }
        let output_norm = roles.affine_layer_norm(&format!("{prefix}ln_f"), hidden)?;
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
            attention_extensions: BTreeMap::new(),
            model_extensions: Default::default(),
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
