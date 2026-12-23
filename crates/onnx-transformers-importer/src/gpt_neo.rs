use crate::{
    affine_decoder::{
        AffineDecoder, GPT_LEARNED_POSITION, GPT_ROLES, GPT_TOKEN_EMBEDDING, NormPlacement,
        Projections, omit_legacy_attention_buffers,
    },
    config::declared_dtype,
    resolver::PreparedDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::dense::{QkvWeights, ResidualKind},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum AttentionKind {
    Global,
    Local,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    #[serde(alias = "num_attention_heads")]
    num_heads: usize,
    #[serde(alias = "num_hidden_layers")]
    num_layers: usize,
    intermediate_size: Option<usize>,
    max_position_embeddings: usize,
    vocab_size: usize,
    layer_norm_epsilon: f32,
    activation_function: Option<String>,
    attention_layers: Option<Vec<AttentionKind>>,
    attention_types: Option<Vec<(Vec<AttentionKind>, usize)>>,
    window_size: Option<usize>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "embed_dropout")]
    _embed_dropout: Option<IgnoredAny>,
    #[serde(rename = "resid_dropout")]
    _resid_dropout: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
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
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

impl Config {
    fn windows(&self) -> Result<Vec<Option<usize>>> {
        let window = self.window_size.unwrap_or(256);
        ensure!(
            window > 0 && i64::try_from(window).is_ok(),
            "GPT-Neo window_size={window} must be positive and fit ONNX Int64; restore the original local window"
        );
        let default = [(vec![AttentionKind::Global, AttentionKind::Local], 12)];
        let mut expanded: Vec<AttentionKind> = Vec::with_capacity(self.num_layers);
        for (pattern, repeats) in self.attention_types.as_deref().unwrap_or(&default) {
            ensure!(
                !pattern.is_empty()
                    && *repeats > 0
                    && pattern
                        .len()
                        .checked_mul(*repeats)
                        .is_some_and(|count| { count <= self.num_layers - expanded.len() }),
                "GPT-Neo attention_types contains an empty or oversized repetition ({repeats} x {} types); make the schedule describe exactly {} layers",
                pattern.len(),
                self.num_layers
            );
            for _ in 0..*repeats {
                expanded.extend(pattern);
            }
        }
        ensure!(
            expanded.len() == self.num_layers,
            "GPT-Neo attention_types expands to {} layers, expected num_layers={}; restore the original schedule",
            expanded.len(),
            self.num_layers
        );
        ensure!(
            self.attention_layers
                .as_ref()
                .is_none_or(|layers| layers == &expanded),
            "GPT-Neo attention_layers disagrees with attention_types; restore matching declared and expanded schedules"
        );
        Ok(expanded
            .into_iter()
            .map(|kind| (kind == AttentionKind::Local).then_some(window))
            .collect())
    }
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let config: Config = serde_json::from_slice(bytes).context(
        "read GPT-Neo config.json; supply the original data-only GPTNeoForCausalLM config",
    )?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["GPTNeoForCausalLM"]),
        "GPT-Neo causal import requires GPTNeoForCausalLM, got {:?}",
        config.architectures
    );
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("num_heads", config.num_heads),
        ("num_layers", config.num_layers),
        ("max_position_embeddings", config.max_position_embeddings),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "GPT-Neo {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_layers <= 512,
        "GPT-Neo num_layers={} exceeds the 512-layer import limit",
        config.num_layers
    );
    ensure!(
        config.hidden_size.is_multiple_of(config.num_heads),
        "GPT-Neo hidden_size={} must be divisible by num_heads={}; restore the original MHA dimensions",
        config.hidden_size,
        config.num_heads
    );
    let inner = config
        .intermediate_size
        .or_else(|| config.hidden_size.checked_mul(4))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context(
            "GPT-Neo intermediate_size (default 4*hidden_size) must be positive and fit ONNX Int64",
        )?;
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "GPT-Neo layer_norm_epsilon={} must be finite and positive; restore the original epsilon",
        config.layer_norm_epsilon
    );
    let activation = match config.activation_function.as_deref().unwrap_or("gelu_new") {
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "GPT-Neo activation_function={other:?} is unsupported; supply a GELU or ReLU checkpoint"
        ),
    };
    let windows = config.windows()?;
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let decoder = AffineDecoder {
        family: "GPT-Neo",
        hidden: config.hidden_size,
        heads: config.num_heads,
        kv_heads: config.num_heads,
        layers: config.num_layers,
        positions: config.max_position_embeddings,
        vocab: config.vocab_size,
        inner,
        epsilon: config.layer_norm_epsilon,
        activation,
        tied: config.tie_word_embeddings.unwrap_or(true),
        head_bias: None,
        roles: GPT_ROLES,
        token_embedding: GPT_TOKEN_EMBEDDING,
        position: GPT_LEARNED_POSITION,
        norm_placement: NormPlacement::PreResidual,
        residual: ResidualKind::Sequential,
        attention_scale: Some(1.0),
    };
    Ok(Box::new(move |source| {
        decoder.bind(dtype, source, |roles, stem, i| {
            let attn = format!("{stem}.attn.attention");
            let hidden = decoder.hidden;
            omit_legacy_attention_buffers(roles, &attn, decoder.positions)?;
            Ok(Projections {
                qkv: QkvWeights::Separate {
                    query: roles.linear(&format!("{attn}.q_proj"), hidden, hidden, false)?,
                    key: roles.linear(&format!("{attn}.k_proj"), hidden, hidden, false)?,
                    value: roles.linear(&format!("{attn}.v_proj"), hidden, hidden, false)?,
                },
                output: roles.linear(&format!("{attn}.out_proj"), hidden, hidden, true)?,
                up: roles.linear(&format!("{stem}.mlp.c_fc"), inner, hidden, true)?,
                down: roles.linear(&format!("{stem}.mlp.c_proj"), hidden, inner, true)?,
                window: windows[i],
            })
        })
    }))
}
