use crate::{
    Roles,
    config::declared_dtype,
    gpt_decoder::{GptDecoder, Position, Projections, omit_legacy_attention_buffers},
    resolver::PreparedDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{QkvWeights, ResidualKind},
    nn::Activation,
};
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
    rotary: Option<bool>,
    #[serde(default, deserialize_with = "rotary_dim")]
    rotary_dim: Option<Option<usize>>,
    multi_query: Option<bool>,
    num_key_value_heads: Option<usize>,
    attention_softmax_in_fp32: Option<bool>,
    scale_attention_softmax_in_fp32: Option<bool>,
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
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "resid_pdrop")]
    _resid_pdrop: Option<IgnoredAny>,
    #[serde(rename = "runner_max_sequence_length")]
    _runner_max_sequence_length: Option<IgnoredAny>,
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
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

fn rotary_dim<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<Option<Option<usize>>, D::Error> {
    Option::deserialize(input).map(Some)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Gpt2,
    GptJ,
    BigCode,
}

pub(crate) fn prepare_gpt2(bytes: &[u8]) -> Result<PreparedDecoder> {
    prepare(bytes, Family::Gpt2)
}

pub(crate) fn prepare_gptj(bytes: &[u8]) -> Result<PreparedDecoder> {
    prepare(bytes, Family::GptJ)
}

pub(crate) fn prepare_bigcode(bytes: &[u8]) -> Result<PreparedDecoder> {
    prepare(bytes, Family::BigCode)
}

fn prepare(bytes: &[u8], family: Family) -> Result<PreparedDecoder> {
    let (name, class) = match family {
        Family::Gpt2 => ("GPT-2", "GPT2LMHeadModel"),
        Family::GptJ => ("GPT-J", "GPTJForCausalLM"),
        Family::BigCode => ("GPTBigCode", "GPTBigCodeForCausalLM"),
    };
    let config: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {name} config.json; supply the original data-only {class} config")
    })?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == [class]),
        "{name} causal import requires {class}, got {:?}",
        config.architectures
    );
    ensure!(
        config.n_ctx.is_none_or(|ctx| ctx == config.n_positions),
        "{name} n_ctx={:?} disagrees with n_positions={}; restore the original attention context",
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
            "{name} {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.n_layer <= 512,
        "{name} n_layer={} exceeds the 512-layer import limit",
        config.n_layer
    );
    ensure!(
        config.n_embd.is_multiple_of(config.n_head),
        "{name} n_embd={} must be divisible by n_head={}; restore the original attention dimensions",
        config.n_embd,
        config.n_head
    );
    let inner = config
        .n_inner
        .or_else(|| config.n_embd.checked_mul(4))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| {
            format!("{name} n_inner (default 4*n_embd) must be positive and fit ONNX Int64")
        })?;
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "{name} layer_norm_epsilon={} must be finite and positive; restore the original epsilon",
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
            "{name} {key}=true is not supported; use a checkpoint without that attention extension"
        );
    }
    let activation = match config.activation_function.as_deref().unwrap_or("gelu_new") {
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "{name} activation_function={other:?} is unsupported; supply a GELU or ReLU checkpoint"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let kv_heads = if family == Family::BigCode {
        let kv_heads = if config.multi_query.unwrap_or(true) {
            1
        } else {
            config.n_head
        };
        ensure!(
            config
                .num_key_value_heads
                .is_none_or(|heads| heads == kv_heads),
            "GPTBigCode num_key_value_heads={:?} disagrees with multi_query and n_head; expected {kv_heads}",
            config.num_key_value_heads
        );
        ensure!(
            config.attention_softmax_in_fp32 != Some(false)
                && config.scale_attention_softmax_in_fp32 != Some(false),
            "GPTBigCode import uses Float32 attention; restore the original Float32 softmax and scaling options"
        );
        kv_heads
    } else {
        ensure!(
            config.multi_query.is_none()
                && config.num_key_value_heads.is_none()
                && config.attention_softmax_in_fp32.is_none()
                && config.scale_attention_softmax_in_fp32.is_none(),
            "{name} does not accept GPTBigCode multi-query or softmax options; restore its original checkpoint config"
        );
        config.n_head
    };
    let (position, residual) = match family {
        Family::Gpt2 | Family::BigCode => {
            ensure!(
                config.rotary != Some(true) && config.rotary_dim.is_none(),
                "{name} uses learned positions; restore a {class} config without rotary dimensions"
            );
            (Position::Learned, ResidualKind::Sequential)
        }
        Family::GptJ => {
            ensure!(
                config.rotary != Some(false) && config.scale_attn_weights != Some(false),
                "GPT-J requires rotary positions and head-width attention scaling; restore the original config"
            );
            let head_width = config.n_embd / config.n_head;
            let width = config.rotary_dim.unwrap_or(Some(64)).unwrap_or(head_width);
            ensure!(
                width > 0 && width <= head_width && width.is_multiple_of(2),
                "GPT-J rotary_dim={width} must be positive, even, and at most head width {head_width}; restore the original rotary prefix"
            );
            (
                Position::AdjacentRotary { width },
                ResidualKind::ParallelSharedNorm,
            )
        }
    };
    let decoder = GptDecoder {
        family: name,
        hidden: config.n_embd,
        heads: config.n_head,
        kv_heads,
        layers: config.n_layer,
        positions: config.n_positions,
        vocab: config.vocab_size,
        inner,
        epsilon: config.layer_norm_epsilon,
        activation,
        tied: config.tie_word_embeddings.unwrap_or(family != Family::GptJ),
        head_bias: family == Family::GptJ,
        position,
        residual,
        attention_scale: (config.scale_attn_weights == Some(false)).then_some(1.),
    };
    if family == Family::GptJ {
        return Ok(Box::new(move |source| {
            decoder.bind(dtype, source, |roles, stem, _| {
                let attn = format!("{stem}.attn");
                let hidden = decoder.hidden;
                omit_legacy_attention_buffers(roles, &attn, decoder.positions)?;
                Ok(Projections {
                    qkv: QkvWeights::Separate {
                        query: roles.linear(&format!("{attn}.q_proj"), hidden, hidden, false)?,
                        key: roles.linear(&format!("{attn}.k_proj"), hidden, hidden, false)?,
                        value: roles.linear(&format!("{attn}.v_proj"), hidden, hidden, false)?,
                    },
                    output: roles.linear(&format!("{attn}.out_proj"), hidden, hidden, false)?,
                    up: roles.linear(&format!("{stem}.mlp.fc_in"), inner, hidden, true)?,
                    down: roles.linear(&format!("{stem}.mlp.fc_out"), hidden, inner, true)?,
                    window: None,
                })
            })
        }));
    }
    if family == Family::BigCode {
        let mqa = config.multi_query.unwrap_or(true);
        let hidden = decoder.hidden;
        let width = hidden / decoder.heads;
        let kv_width = decoder.kv_heads * width;
        let fused = kv_width.checked_mul(2).and_then(|n| hidden.checked_add(n))
            .filter(|&n| i64::try_from(n).is_ok())
            .context("GPTBigCode fused QKV width exceeds ONNX Int64; restore the original projection dimensions")?;
        return Ok(Box::new(move |source| {
            decoder.bind(dtype, source, |roles, stem, _| {
                let attn = format!("{stem}.attn");
                omit_legacy_attention_buffers(roles, &attn, decoder.positions)?;
                let projection = roles.linear(&format!("{attn}.c_attn"), fused, hidden, true)?;
                let qkv = if mqa {
                    QkvWeights::Fused {
                        projection,
                        widths: [hidden, kv_width, kv_width],
                        output_biases: None,
                    }
                } else {
                    QkvWeights::Grouped {
                        projection,
                        groups: decoder.heads,
                        widths: [width; 3],
                    }
                };
                Ok(Projections {
                    qkv,
                    output: roles.linear(&format!("{attn}.c_proj"), hidden, hidden, true)?,
                    up: roles.linear(&format!("{stem}.mlp.c_fc"), inner, hidden, true)?,
                    down: roles.linear(&format!("{stem}.mlp.c_proj"), hidden, inner, true)?,
                    window: None,
                })
            })
        }));
    }
    let qkv = decoder
        .hidden
        .checked_mul(3)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("GPT-2 3*n_embd exceeds ONNX Int64; restore the original QKV dimensions")?;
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
