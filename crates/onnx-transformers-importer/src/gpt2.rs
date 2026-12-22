use crate::{
    Roles,
    config::declared_dtype,
    learned_decoder::{LearnedDecoder, Projections, omit_legacy_attention_buffers},
    resolver::PreparedDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{component::LinearWeights, models::dense::QkvWeights, nn::Activation};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(alias = "hidden_size")]
    n_embd: usize,
    #[serde(alias = "num_attention_heads")]
    n_head: usize,
    #[serde(alias = "num_hidden_layers")]
    n_layer: usize,
    #[serde(alias = "max_position_embeddings")]
    n_positions: usize,
    n_ctx: Option<usize>,
    n_inner: Option<usize>,
    vocab_size: usize,
    activation_function: Option<String>,
    layer_norm_epsilon: f32,
    tie_word_embeddings: Option<bool>,
    scale_attn_weights: Option<bool>,
    scale_attn_by_inverse_layer_idx: Option<bool>,
    reorder_and_upcast_attn: Option<bool>,
    add_cross_attention: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attn_pdrop")]
    _attn_pdrop: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "embd_pdrop")]
    _embd_pdrop: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "resid_pdrop")]
    _resid_pdrop: Option<IgnoredAny>,
    #[serde(rename = "summary_activation")]
    _summary_activation: Option<IgnoredAny>,
    #[serde(rename = "summary_first_dropout")]
    _summary_first_dropout: Option<IgnoredAny>,
    #[serde(rename = "summary_proj_to_labels")]
    _summary_proj_to_labels: Option<IgnoredAny>,
    #[serde(rename = "summary_type")]
    _summary_type: Option<IgnoredAny>,
    #[serde(rename = "summary_use_proj")]
    _summary_use_proj: Option<IgnoredAny>,
    #[serde(rename = "task_specific_params")]
    _task_specific_params: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let config: Config = serde_json::from_slice(bytes)
        .context("read GPT-2 config.json; supply the original data-only GPT2LMHeadModel config")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["GPT2LMHeadModel"]),
        "GPT-2 causal import requires GPT2LMHeadModel, got {:?}",
        config.architectures
    );
    ensure!(
        config.n_ctx.is_none_or(|ctx| ctx == config.n_positions),
        "GPT-2 n_ctx={:?} disagrees with n_positions={}; restore the original attention context",
        config.n_ctx,
        config.n_positions
    );
    for (field, value) in [
        ("n_embd", config.n_embd),
        ("n_head", config.n_head),
        ("n_layer", config.n_layer),
        ("n_positions", config.n_positions),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "GPT-2 {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.n_layer <= 512,
        "GPT-2 n_layer={} exceeds the 512-layer import limit",
        config.n_layer
    );
    ensure!(
        config.n_embd.is_multiple_of(config.n_head),
        "GPT-2 n_embd={} must be divisible by n_head={}; restore the original MHA dimensions",
        config.n_embd,
        config.n_head
    );
    let qkv = config
        .n_embd
        .checked_mul(3)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("GPT-2 3*n_embd exceeds ONNX Int64; restore the original QKV dimensions")?;
    let inner = config
        .n_inner
        .or_else(|| config.n_embd.checked_mul(4))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context("GPT-2 n_inner (default 4*n_embd) must be positive and fit ONNX Int64")?;
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "GPT-2 layer_norm_epsilon={} must be finite and positive; restore the original epsilon",
        config.layer_norm_epsilon
    );
    for (key, enabled) in [
        ("add_cross_attention", config.add_cross_attention),
        ("reorder_and_upcast_attn", config.reorder_and_upcast_attn),
        (
            "scale_attn_by_inverse_layer_idx",
            config.scale_attn_by_inverse_layer_idx,
        ),
    ] {
        ensure!(
            enabled != Some(true),
            "GPT-2 {key}=true is not supported; use a checkpoint without that attention extension"
        );
    }
    let activation = match config.activation_function.as_deref().unwrap_or("gelu_new") {
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "GPT-2 activation_function={other:?} is unsupported; supply a GELU or ReLU checkpoint"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let decoder = LearnedDecoder {
        family: "GPT-2",
        hidden: config.n_embd,
        heads: config.n_head,
        layers: config.n_layer,
        positions: config.n_positions,
        vocab: config.vocab_size,
        inner,
        epsilon: config.layer_norm_epsilon,
        activation,
        tied: config.tie_word_embeddings.unwrap_or(true),
        attention_scale: (config.scale_attn_weights == Some(false)).then_some(1.),
    };
    Ok(Box::new(move |source| {
        let hidden = decoder.hidden;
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
        let mut definition = decoder.bind(dtype, source, |roles, stem, _| {
            omit_legacy_attention_buffers(roles, &format!("{stem}.attn"), decoder.positions)?;
            Ok(Projections {
                qkv: QkvWeights::Fused {
                    projection: conv1d(roles, &format!("{stem}.attn.c_attn"), hidden, qkv)?,
                    widths: [hidden; 3],
                    output_biases: None,
                },
                output: conv1d(roles, &format!("{stem}.attn.c_proj"), hidden, hidden)?,
                up: conv1d(roles, &format!("{stem}.mlp.c_fc"), hidden, inner)?,
                down: conv1d(roles, &format!("{stem}.mlp.c_proj"), inner, hidden)?,
                window: None,
            })
        })?;
        definition.model_extensions.input_major_projections = input_major_projections;
        Ok(definition)
    }))
}
