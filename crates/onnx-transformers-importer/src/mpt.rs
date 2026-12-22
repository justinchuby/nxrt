use crate::{DecoderDefinition, HEAD, Roles, config::declared_dtype, resolver::PreparedDecoder};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseWeights, FeedForwardWeights, FinishDefinition,
        NormalizationKind, PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const EMBEDDING: &str = "transformer.wte.weight";

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attention {
    attn_type: Option<String>,
    clip_qkv: Option<f32>,
    softmax_scale: Option<f32>,
    prefix_lm: Option<bool>,
    qk_ln: Option<bool>,
    attn_uses_sequence_id: Option<bool>,
    alibi: Option<bool>,
    alibi_bias_max: Option<usize>,
    #[serde(rename = "attn_impl")]
    _attn_impl: Option<IgnoredAny>,
    #[serde(rename = "attn_pdrop")]
    _attn_pdrop: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(alias = "hidden_size")]
    d_model: usize,
    #[serde(alias = "num_attention_heads")]
    n_heads: usize,
    #[serde(alias = "num_hidden_layers")]
    n_layers: usize,
    max_seq_len: usize,
    vocab_size: usize,
    expansion_ratio: Option<usize>,
    layer_norm_epsilon: Option<f32>,
    no_bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    norm_type: Option<String>,
    logit_scale: Option<IgnoredAny>,
    attn_config: Option<Attention>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "emb_pdrop")]
    _emb_pdrop: Option<IgnoredAny>,
    #[serde(rename = "resid_pdrop")]
    _resid_pdrop: Option<IgnoredAny>,
    #[serde(rename = "embedding_fraction")]
    _embedding_fraction: Option<IgnoredAny>,
    #[serde(rename = "init_device")]
    _init_device: Option<IgnoredAny>,
    #[serde(rename = "init_config")]
    _init_config: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "learned_pos_emb")]
    _learned_pos_emb: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

struct Profile {
    epsilon: f32,
    inner: usize,
    fused_width: usize,
    clip: Option<f32>,
    scale: Option<f32>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let mut config: Config = serde_json::from_slice(bytes)
        .context("read MPT config.json; supply the original data-only MptForCausalLM config")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["MptForCausalLM"]),
        "MPT causal import requires MptForCausalLM, got {:?}",
        config.architectures
    );
    ensure!(
        config.no_bias != Some(false),
        "MPT import requires the original bias-free projections"
    );
    ensure!(
        config.expansion_ratio.is_none_or(|n| n == 4),
        "MPT expansion_ratio={:?} is unsupported; supply an original fourfold GELU MLP checkpoint",
        config.expansion_ratio
    );
    ensure!(
        config
            .norm_type
            .as_deref()
            .is_none_or(|t| matches!(t, "layernorm" | "low_precision_layernorm")),
        "MPT norm_type={:?} is unsupported; supply the original centered LayerNorm checkpoint",
        config.norm_type
    );
    ensure!(
        config.logit_scale.is_none(),
        "MPT logit_scale is not part of the native Transformers profile; supply the original unscaled logits checkpoint"
    );
    for (field, n) in [
        ("d_model", config.d_model),
        ("n_heads", config.n_heads),
        ("n_layers", config.n_layers),
        ("max_seq_len", config.max_seq_len),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "MPT {field}={n} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.n_layers <= 512,
        "MPT n_layers={} exceeds the 512-layer import limit",
        config.n_layers
    );
    ensure!(
        config.d_model.is_multiple_of(config.n_heads),
        "MPT d_model={} must be divisible by n_heads={}; restore the original attention dimensions",
        config.d_model,
        config.n_heads
    );
    let inner = config
        .d_model
        .checked_mul(4)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("MPT 4*d_model exceeds ONNX Int64; restore the original MLP dimensions")?;
    let fused_width = config
        .d_model
        .checked_mul(3)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("MPT 3*d_model exceeds ONNX Int64; restore the original QKV dimensions")?;
    let epsilon = config.layer_norm_epsilon.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "MPT layer_norm_epsilon={epsilon} must be finite and positive"
    );
    let attn = config.attn_config.take().unwrap_or_default();
    ensure!(
        attn.attn_type
            .as_deref()
            .is_none_or(|kind| kind == "multihead_attention"),
        "MPT attn_type={:?} is unsupported; supply a multihead_attention checkpoint",
        attn.attn_type
    );
    ensure!(
        attn.alibi != Some(false) && attn.alibi_bias_max.is_none_or(|n| n == 8),
        "MPT import requires ALiBi with alibi_bias_max=8, the native Transformers profile"
    );
    for (field, value) in [
        ("prefix_lm", attn.prefix_lm),
        ("qk_ln", attn.qk_ln),
        ("attn_uses_sequence_id", attn.attn_uses_sequence_id),
    ] {
        ensure!(
            value != Some(true),
            "MPT attn_config.{field}=true is unsupported; supply the original causal attention layout"
        );
    }
    ensure!(
        attn.clip_qkv
            .is_none_or(|clip| clip.is_finite() && clip >= 0.),
        "MPT clip_qkv={:?} must be finite and nonnegative; restore the original clip bound",
        attn.clip_qkv
    );
    ensure!(
        attn.softmax_scale.is_none_or(f32::is_finite),
        "MPT softmax_scale={:?} must be finite; restore the original attention coefficient",
        attn.softmax_scale
    );
    let profile = Profile {
        epsilon,
        inner,
        fused_width,
        clip: attn.clip_qkv.filter(|&clip| clip > 0.),
        scale: attn.softmax_scale,
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(config, profile, dtype, source)
    }))
}

fn alibi_slopes(heads: usize) -> Result<Vec<f32>> {
    let span = heads.checked_next_power_of_two().context(
        "MPT n_heads overflows the ALiBi slope span; restore the original attention dimensions",
    )?;
    let step = 8. / span as f32;
    let slope = |i| (-(i as f32) * step).exp2();
    Ok(if span == heads {
        (1..=span).map(slope).collect()
    } else {
        (2..=span)
            .step_by(2)
            .chain((1..=span).step_by(2))
            .take(heads)
            .map(slope)
            .collect()
    })
}

fn definition(
    config: Config,
    profile: Profile,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "MPT checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = config.d_model;
    let heads = config.n_heads;
    let width = hidden / heads;
    let vocab = config.vocab_size;
    let mut roles = Roles::new(source, EMBEDDING, dtype)?;
    let embedding = roles.take(EMBEDDING, &[vocab, hidden])?;
    let slopes = alibi_slopes(heads)?;
    let head = if config.tie_word_embeddings.unwrap_or(true) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(EMBEDDING),
                "MPT tied {HEAD} differs from {EMBEDDING}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        embedding.clone()
    } else {
        roles.take(HEAD, &[vocab, hidden])?
    };
    let mut layers = Vec::with_capacity(config.n_layers);
    for i in 0..config.n_layers {
        let stem = format!("transformer.blocks.{i}");
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: profile.clip,
                norm: Some(roles.norm(&format!("{stem}.norm_1.weight"), hidden)?),
                post_norm: None,
                qkv: QkvWeights::Fused {
                    projection: roles.linear(
                        &format!("{stem}.attn.Wqkv"),
                        profile.fused_width,
                        hidden,
                        false,
                    )?,
                    widths: [hidden; 3],
                    output_biases: None,
                },
                output: roles.linear(&format!("{stem}.attn.out_proj"), hidden, hidden, false)?,
                query_key_norm: QueryKeyNorm::None,
                mask: CausalMaskPolicy::AppendLinearBias {
                    slopes: slopes.clone(),
                },
                query_heads: heads,
                kv_heads: heads,
                rotary_width: None,
                declared_key_width: Some(width),
                declared_value_width: Some(width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: roles.linear(
                        &format!("{stem}.ffn.up_proj"),
                        profile.inner,
                        hidden,
                        false,
                    )?,
                    down: roles.linear(
                        &format!("{stem}.ffn.down_proj"),
                        hidden,
                        profile.inner,
                        false,
                    )?,
                }),
                norm: Some(roles.norm(&format!("{stem}.norm_2.weight"), hidden)?),
                post_norm: None,
                declared_width: Some(profile.inner),
            },
        });
    }
    let output_norm = roles.norm("transformer.norm_f.weight", hidden)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected MPT tensor {name:?}; restore the original bias-free ALiBi decoder layout"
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
            activation: Activation::GeluErf,
            hidden,
            max_sequence_length: config.max_seq_len,
            declared_input_vocab: Some(vocab),
            epsilon: profile.epsilon,
            position: PositionEncoding::None,
            attention_scale: profile.scale,
            weights: DenseWeights {
                embedding,
                output_norm,
                output: LinearWeights {
                    weight: head,
                    bias: None,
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
