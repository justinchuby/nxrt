use crate::{DecoderDefinition, HEAD, Roles, config::declared_dtype, resolver::PreparedDecoder};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseModelExtensions, DenseWeights, FeedForwardWeights,
        FinishDefinition, NormalizationKind, NormalizationWeights, PositionEncoding, QkvWeights,
        QueryKeyNorm, ResidualKind,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::{BTreeMap, BTreeSet};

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
    Ok(Box::new(move |source| {
        definition(&config, qkv, inner, activation, dtype, source)
    }))
}

fn definition(
    config: &Config,
    qkv_width: usize,
    inner: usize,
    activation: Activation,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "GPT-2 checkpoint exceeds the 16384-tensor limit; select a supported model"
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
            "GPT-2 must contain exactly one of {prefixed:?} or {bare:?}; restore the original checkpoint namespace"
        ),
    };
    let hidden = config.n_embd;
    let vocab = config.vocab_size;
    let embedding_key = format!("{prefix}wte.weight");
    let mut roles = Roles::new(source, &embedding_key, dtype)?;
    let embedding = roles.take(&embedding_key, &[vocab, hidden])?;
    let position = roles.take(
        &format!("{prefix}wpe.weight"),
        &[config.n_positions, hidden],
    )?;
    let head = if config.tie_word_embeddings.unwrap_or(true) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(&embedding_key),
                "GPT-2 tied {HEAD} differs from {embedding_key}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        embedding.clone()
    } else {
        roles.take(HEAD, &[vocab, hidden])?
    };

    let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<NormalizationWeights> {
        Ok(NormalizationWeights::Affine {
            scale: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: Some(roles.take(&format!("{stem}.bias"), &[hidden])?),
        })
    };
    let mut input_major_projections = BTreeSet::new();
    let mut conv1d = |roles: &mut Roles<'_>, stem: &str, input, output| -> Result<LinearWeights> {
        let weight = roles.take(&format!("{stem}.weight"), &[input, output])?;
        input_major_projections.insert(weight.clone());
        Ok(LinearWeights {
            weight,
            bias: Some(roles.take(&format!("{stem}.bias"), &[output])?),
            scale: None,
        })
    };
    let head_width = hidden / config.n_head;
    let mut layers = Vec::with_capacity(config.n_layer);
    for i in 0..config.n_layer {
        let stem = format!("{prefix}h.{i}");
        omit_legacy_attention_buffers(&mut roles, &format!("{stem}.attn"), config.n_positions)?;
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: Some(norm(&mut roles, &format!("{stem}.ln_1"))?),
                post_norm: None,
                qkv: QkvWeights::Fused {
                    projection: conv1d(
                        &mut roles,
                        &format!("{stem}.attn.c_attn"),
                        hidden,
                        qkv_width,
                    )?,
                    widths: [hidden; 3],
                    output_biases: None,
                },
                output: conv1d(&mut roles, &format!("{stem}.attn.c_proj"), hidden, hidden)?,
                query_key_norm: QueryKeyNorm::None,
                mask: CausalMaskPolicy::AppendOrder { window: None },
                query_heads: config.n_head,
                kv_heads: config.n_head,
                rotary_width: None,
                declared_key_width: Some(head_width),
                declared_value_width: Some(head_width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: conv1d(&mut roles, &format!("{stem}.mlp.c_fc"), hidden, inner)?,
                    down: conv1d(&mut roles, &format!("{stem}.mlp.c_proj"), inner, hidden)?,
                }),
                norm: Some(norm(&mut roles, &format!("{stem}.ln_2"))?),
                post_norm: None,
                declared_width: Some(inner),
            },
        });
    }
    let output_norm = norm(&mut roles, &format!("{prefix}ln_f"))?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected GPT-2 tensor {name:?}; restore the original causal decoder layout"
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
            activation,
            hidden,
            max_sequence_length: config.n_positions,
            declared_input_vocab: Some(vocab),
            epsilon: config.layer_norm_epsilon,
            position: PositionEncoding::LearnedAbsolute {
                embedding: position,
            },
            attention_scale: (config.scale_attn_weights == Some(false)).then_some(1.),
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
        model_extensions: DenseModelExtensions {
            input_major_projections,
            ..Default::default()
        },
    })
}

fn omit_legacy_attention_buffers(roles: &mut Roles<'_>, stem: &str, context: usize) -> Result<()> {
    // Modern GPT-2 constructs its causal mask; it does not read these legacy buffers.
    let mask = format!("{stem}.bias");
    if let Some(tensor) = roles.source.remove(mask.as_str()) {
        ensure!(
            tensor.shape == [1, 1, context, context]
                && matches!(
                    tensor.dtype,
                    DataType::Bool | DataType::Uint8 | DataType::Float32
                ),
            "GPT-2 legacy {mask} must be Bool, UInt8, or Float32 [1, 1, {context}, {context}]; restore the original causal buffer"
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
            "GPT-2 legacy {masked} must be a scalar floating buffer; restore the original mask metadata"
        );
    }
    Ok(())
}
