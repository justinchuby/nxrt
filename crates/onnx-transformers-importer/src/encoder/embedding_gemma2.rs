use super::{EncoderTask, PreparedEncoder};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, bail, ensure};
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights, RotaryFactors, RotaryLayout},
        encoder::{
            EncoderDefinition, EncoderFfn, EncoderHead, EncoderLayerDefinition,
            EncoderNormPlacement, EncoderPooling, EncoderPosEncoding, EncoderPositions,
            EncoderQkNorm, NormSpec, PerLayerEmbedInput, PerLayerEmbedLayer,
        },
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize};

const TEXT_TYPE: &str = "embedding_gemma2_text";
const PARENT_TYPE: &str = "embedding_gemma2";
pub(crate) const TEXT: FamilyRegistration =
    FamilyRegistration::new(TEXT_TYPE).with_encoder(prepare, true);
pub(crate) const COMPOSITE: FamilyRegistration =
    FamilyRegistration::new(PARENT_TYPE).with_encoder(prepare, true);

#[derive(Deserialize)]
struct Envelope {
    model_type: String,
    architectures: Option<Vec<String>>,
    text_config: Option<Config>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    vocab_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    hidden_size_per_layer_input: NonZeroUsize,
    embedding_dim: NonZeroUsize,
    rms_norm_eps: Option<f32>,
    hidden_activation: Option<String>,
    attention_bias: Option<bool>,
    sliding_window: NonZeroUsize,
    layer_types: Vec<String>,
    #[serde(default)]
    per_layer_config: BTreeMap<String, Layout>,
    rope_parameters: BTreeMap<String, Rope>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    head_dim: Option<NonZeroUsize>,
    num_key_value_heads: Option<NonZeroUsize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

struct Layer {
    head_width: usize,
    kv_heads: usize,
    theta: f64,
    window: Option<usize>,
}

impl Config {
    fn layers(&self) -> Result<Vec<Layer>> {
        let count = self.num_hidden_layers.get();
        ensure!(
            self.model_type == TEXT_TYPE
                && count <= 512
                && self.layer_types.len() == count
                && self
                    .layer_types
                    .last()
                    .is_some_and(|x| x == "full_attention"),
            "EmbeddingGemma 2 requires 1–512 declared layer types ending in full attention, with overrides inside the original stack"
        );
        let mut overrides = BTreeMap::new();
        for (key, layout) in &self.per_layer_config {
            let i = key.parse::<usize>().ok().filter(|&i| i < count && key.bytes().all(|b| b.is_ascii_digit()))
                .with_context(|| format!("EmbeddingGemma 2 per_layer_config key {key:?} is not an index in 0..{count}"))?;
            ensure!(
                overrides.insert(i, layout).is_none(),
                "EmbeddingGemma 2 has multiple per_layer_config entries for layer {i}"
            );
        }
        let window = self
            .sliding_window
            .get()
            .checked_mul(2)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("EmbeddingGemma 2 sliding_window doubled width must fit Int64")?;
        self.layer_types.iter().enumerate().map(|(i, kind)| {
            let local = match kind.as_str() {
                "full_attention" => None,
                "sliding_attention" => Some(window),
                _ => bail!("EmbeddingGemma 2 layer {i} has unsupported attention type {kind:?}"),
            };
            let override_ = overrides.get(&i);
            let head = override_.and_then(|c| c.head_dim).unwrap_or(self.head_dim).get();
            let kv = override_.and_then(|c| c.num_key_value_heads).unwrap_or(self.num_key_value_heads).get();
            let heads = self.num_attention_heads.get();
            ensure!(head.is_multiple_of(2) && heads.is_multiple_of(kv)
                && head.checked_mul(heads).is_some_and(|n| i64::try_from(n).is_ok()),
                "EmbeddingGemma 2 layer {i} needs even head width and valid grouped-query projection dimensions; got {head}, {heads}, {kv}");
            let rope = self.rope_parameters.get(kind).with_context(|| format!("EmbeddingGemma 2 rope_parameters is missing {kind}"))?;
            ensure!(rope.rope_type == "default" && rope.rope_theta.is_finite() && rope.rope_theta > 0.,
                "EmbeddingGemma 2 {kind} requires default RoPE with positive finite theta");
            Ok(Layer { head_width: head, kv_heads: kv, theta: rope.rope_theta, window: local })
        }).collect()
    }
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    ensure!(
        task == EncoderTask::Features,
        "EmbeddingGemma 2 exports text-token features; use the feature encoder importer"
    );
    let envelope: Envelope =
        serde_json::from_slice(bytes).context("read EmbeddingGemma 2 config.json")?;
    let (config, prefixes): (Config, &[&str]) = match envelope.model_type.as_str() {
        TEXT_TYPE
            if envelope
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["EmbeddingGemma2TextModel"]) =>
        {
            (
                serde_json::from_slice(bytes)
                    .context("read standalone EmbeddingGemma 2 text geometry")?,
                &[""],
            )
        }
        PARENT_TYPE
            if envelope
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["EmbeddingGemma2Model"]) =>
        {
            (
                envelope
                    .text_config
                    .context("EmbeddingGemma 2 parent requires text_config")?,
                &["language_model.", "model.language_model."],
            )
        }
        name => bail!(
            "unsupported EmbeddingGemma 2 identity {name:?} / {:?}; use the original text or parent checkpoint",
            envelope.architectures
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?.or(
        declared_dtype(envelope.dtype.as_deref(), envelope.torch_dtype.as_deref())?,
    );
    let geometries = config.layers()?;
    let h = config.hidden_size.get();
    let heads = config.num_attention_heads.get();
    let p = config.hidden_size_per_layer_input.get();
    let inner = config.intermediate_size.get();
    let vocab = config.vocab_size.get();
    let out = config.embedding_dim.get();
    let limit = config.max_position_embeddings.get();
    let epsilon = config.rms_norm_eps.unwrap_or(1e-6);
    ensure!(
        epsilon.is_finite()
            && epsilon > 0.
            && config
                .hidden_activation
                .as_deref()
                .is_none_or(|a| a == "gelu_new" || a == "gelu_pytorch_tanh")
            && [h, p, inner, vocab, out, limit]
                .into_iter()
                .all(|n| i64::try_from(n).is_ok()),
        "EmbeddingGemma 2 requires positive Int64 widths, a positive RMS epsilon, and tanh GELU"
    );
    let packed = p
        .checked_mul(geometries.len())
        .filter(|&n| i64::try_from(n).is_ok())
        .context("EmbeddingGemma 2 packed per-layer input width exceeds Int64")?;
    Ok(Box::new(move |source| {
        let mut present = prefixes.iter().copied().filter(|p| {
            source
                .tensors()
                .any(|(key, _)| key == format!("{p}embed_tokens.weight"))
        });
        let (Some(prefix), None) = (present.next(), present.next()) else {
            bail!("EmbeddingGemma 2 requires exactly one original text embedding namespace");
        };
        let mut r = Roles::in_namespace(source, prefix, "embed_tokens.weight", dtype)?;
        let norm = |r: &mut Roles<'_>, role: &str, width| -> Result<NormSpec> {
            Ok(NormSpec {
                kind: NormalizationKind::Rms,
                weight: r.take(&format!("{role}.weight"), &[width])?,
                bias: None,
                epsilon,
            })
        };
        let embedding = r.take("embed_tokens.weight", &[vocab, h])?;
        let embedding_scale = (h as f32).sqrt();
        let per_layer_input = Some(PerLayerEmbedInput {
            model_proj: r.linear("ple.per_layer_model_projection", packed, h, false)?,
            proj_norm: norm(&mut r, "ple.per_layer_projection_norm", p)?,
            per_layer_width: p,
        });
        let bias = config.attention_bias.unwrap_or(false);
        let mut layers = Vec::with_capacity(geometries.len());
        for (i, g) in geometries.into_iter().enumerate() {
            let layer = |s| format!("layers.{i}.{s}");
            let q = g.head_width * heads;
            let kv = g.head_width * g.kv_heads;
            layers.push(
                EncoderLayerDefinition {
                    heads,
                    kv_heads: g.kv_heads,
                    head_width: g.head_width,
                    attention_scale: 1.,
                    qkv: QkvWeights::Separate {
                        query: r.linear(&layer("self_attn.q_proj"), q, h, bias)?,
                        key: r.linear(&layer("self_attn.k_proj"), kv, h, bias)?,
                        value: r.linear(&layer("self_attn.v_proj"), kv, h, bias)?,
                    },
                    qk_norm: EncoderQkNorm::PerHeadRms {
                        query: r.take(&layer("self_attn.q_norm.weight"), &[g.head_width])?,
                        key: r.take(&layer("self_attn.k_norm.weight"), &[g.head_width])?,
                        epsilon,
                        unit_v_rms: true,
                    },
                    attn_out: r.linear(&layer("self_attn.o_proj"), h, q, bias)?,
                    positional: EncoderPosEncoding::Rotary {
                        base: g.theta,
                        scale: 1.,
                        layout: RotaryLayout::SplitHalves,
                        rotary_width: g.head_width,
                        factors: RotaryFactors::None,
                        cos_sin_scale: 1.,
                        yarn: None,
                    },
                    symmetric_window: g.window,
                    attn_norm: Some(norm(&mut r, &layer("input_layernorm"), h)?),
                    attn_post_norm: Some(norm(&mut r, &layer("post_attention_layernorm"), h)?),
                    attn_norm_2: None,
                    ffn_norm: Some(norm(&mut r, &layer("pre_feedforward_layernorm"), h)?),
                    ffn_post_norm: Some(norm(&mut r, &layer("post_feedforward_layernorm"), h)?),
                    ffn_pre_dwconv: None,
                    ffn: EncoderFfn::Gated {
                        gate: r.linear(&layer("mlp.gate_proj"), inner, h, false)?,
                        up: r.linear(&layer("mlp.up_proj"), inner, h, false)?,
                        down: r.linear(&layer("mlp.down_proj"), h, inner, false)?,
                        activation: Activation::GeluTanh,
                    },
                    per_layer_embed: Some(PerLayerEmbedLayer {
                        inp_gate: r.linear(
                            &layer("ple_block.per_layer_input_gate"),
                            p,
                            h,
                            false,
                        )?,
                        proj: r.linear(&layer("ple_block.per_layer_projection"), h, p, false)?,
                        post_norm: norm(&mut r, &layer("ple_block.post_per_layer_input_norm"), h)?,
                        out_scale: r.take(&layer("layer_scalar"), &[1])?,
                    }),
                }
                .into(),
            );
        }
        let final_norm = Some(norm(&mut r, "norm", h)?);
        let projection = r.linear("embedding_projection", out, h, false)?;
        ensure!(
            r.source.is_empty(),
            "unexpected EmbeddingGemma 2 tensor under {prefix:?}: {:?}",
            r.source.keys().next()
        );
        Ok((
            EncoderDefinition {
                arch: envelope.model_type,
                hidden: h,
                context: limit,
                input_vocab: vocab,
                embedding,
                embedding_scale,
                token_embd_proj: None,
                token_types: None,
                position_embedding: None,
                embedding_norm: None,
                mask_embeddings: false,
                norm_placement: EncoderNormPlacement::PreAndPostNorm,
                per_layer_input,
                layers,
                first_layer_convolution: None,
                final_norm,
                head: EncoderHead::HiddenStates {
                    projections: vec![projection],
                    output_dim: out,
                },
                pooling: EncoderPooling::None,
                t5_decoder: None,
                tensors: r.bindings,
            },
            EncoderPositions::SequenceOrder,
        ))
    }))
}
