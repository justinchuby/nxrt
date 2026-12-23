use crate::{
    affine_decoder::{AffineDecoder, GPT_ROLES, NormPlacement, Position},
    config::declared_dtype,
    resolver::PreparedDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{models::dense::ResidualKind, nn::Activation};
use serde::{Deserialize, de::IgnoredAny};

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
    n_special: Option<usize>,
    vocab_size: usize,
    afn: Option<String>,
    layer_norm_epsilon: Option<f32>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attn_pdrop")]
    _attn_pdrop: Option<IgnoredAny>,
    #[serde(rename = "embd_pdrop")]
    _embd_pdrop: Option<IgnoredAny>,
    #[serde(rename = "resid_pdrop")]
    _resid_pdrop: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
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
    #[serde(rename = "predict_special_tokens")]
    _predict_special_tokens: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let c: Config = serde_json::from_slice(bytes).context(
        "read OpenAI GPT config.json; supply the original data-only OpenAIGPTLMHeadModel config",
    )?;
    ensure!(
        c.architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["OpenAIGPTLMHeadModel"]),
        "OpenAI GPT causal import requires OpenAIGPTLMHeadModel; got {:?}",
        c.architectures
    );
    ensure!(
        c.n_ctx.is_none_or(|ctx| ctx == c.n_positions),
        "OpenAI GPT n_ctx={:?} disagrees with n_positions={}; restore the original attention context",
        c.n_ctx,
        c.n_positions
    );
    ensure!(
        c.n_special.unwrap_or(0) == 0,
        "OpenAI GPT n_special={:?} declares legacy extra vocabulary rows; supply a checkpoint with the entire token table declared by vocab_size and n_special=0",
        c.n_special
    );
    for (field, n) in [
        ("n_embd", c.n_embd),
        ("n_head", c.n_head),
        ("n_layer", c.n_layer),
        ("n_positions", c.n_positions),
        ("vocab_size", c.vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "OpenAI GPT {field}={n} must be positive and fit ONNX Int64; restore the original checkpoint dimensions"
        );
    }
    ensure!(
        c.n_layer <= 512 && c.n_embd.is_multiple_of(c.n_head),
        "OpenAI GPT requires at most 512 layers and n_embd divisible by n_head; got layers={}, n_embd={}, n_head={}",
        c.n_layer,
        c.n_embd,
        c.n_head
    );
    let inner = c
        .n_embd
        .checked_mul(4)
        .filter(|&n| i64::try_from(n).is_ok())
        .context(
            "OpenAI GPT 4*n_embd exceeds ONNX Int64; restore the original feed-forward width",
        )?;
    let epsilon = c.layer_norm_epsilon.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "OpenAI GPT layer_norm_epsilon={epsilon} must be finite and positive; restore the original normalization epsilon"
    );
    let activation = match c.afn.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "OpenAI GPT afn={other:?} is unsupported; supply an original GELU, ReLU or SiLU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    AffineDecoder {
        family: "OpenAI GPT",
        hidden: c.n_embd,
        heads: c.n_head,
        kv_heads: c.n_head,
        layers: c.n_layer,
        positions: c.n_positions,
        vocab: c.vocab_size,
        inner,
        epsilon,
        activation,
        tied: c.tie_word_embeddings.unwrap_or(true),
        head_bias: None,
        roles: GPT_ROLES,
        token_embedding: "tokens_embed.weight",
        position: Position::Learned {
            weight: "positions_embed.weight",
        },
        norm_placement: NormPlacement::PostResidual,
        residual: ResidualKind::Sequential,
        attention_scale: None,
    }
    .prepare_conv1d(dtype)
}
