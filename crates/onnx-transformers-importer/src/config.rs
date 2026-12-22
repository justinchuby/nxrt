mod attention;
mod normalization;
mod rotary;
mod routing;

use crate::registry::ModelProfile;
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::models::dense::RotaryFactors;
use rotary::RopeParameters;
use serde::{Deserialize, Deserializer, de::IgnoredAny};

pub(crate) use attention::{AttentionBias, QkNorm, WindowPolicy};
pub(crate) use normalization::{Gains, Normalization};
pub(crate) use rotary::{RopeLayers, RopePolicy};
pub(crate) use routing::{ExpertPolicy, Experts};

/// Shared causal checkpoint schema. The selected profile rejects fields that
/// belong to another architecture; unknown source fields always fail closed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    hidden_act: String,
    rms_norm_eps: Option<f32>,
    layer_norm_eps: Option<f32>,
    clip_qkv: Option<f32>,
    rope_theta: Option<f64>,
    rope_parameters: Option<RopeParameters>,
    rope_scaling: Option<RopeParameters>,
    partial_rotary_factor: Option<f64>,
    no_rope_layers: Option<Vec<u8>>,
    no_rope_layer_interval: Option<usize>,
    attention_bias: Option<bool>,
    use_qkv_bias: Option<bool>,
    use_parallel_residual: Option<bool>,
    qk_layernorm: Option<bool>,
    use_sliding_window: Option<bool>,
    #[serde(default, deserialize_with = "present_window")]
    sliding_window: Option<Option<usize>>,
    max_window_layers: Option<usize>,
    sliding_window_pattern: Option<IgnoredAny>,
    layer_types: Option<Vec<String>>,
    embedding_multiplier: Option<f32>,
    residual_multiplier: Option<f32>,
    logits_scaling: Option<f32>,
    attention_multiplier: Option<f32>,
    num_local_experts: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    decoder_sparse_step: Option<usize>,
    mlp_only_layers: Option<Vec<usize>>,
    norm_topk_prob: Option<bool>,
    output_router_logits: Option<bool>,
    router_aux_loss_coef: Option<f32>,
    router_jitter_noise: Option<f32>,
    #[serde(default)]
    mlp_bias: bool,
    tie_word_embeddings: Option<bool>,
    pretraining_tp: Option<usize>,
    torch_dtype: Option<String>,
    dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
}

fn present_window<'de, D: Deserializer<'de>>(input: D) -> Result<Option<Option<usize>>, D::Error> {
    Option::deserialize(input).map(Some)
}

pub(crate) struct Geometry {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub query_width: usize,
    pub kv_width: usize,
    pub rope_theta: f64,
    pub rotary_width: usize,
    pub rotary_factors: RotaryFactors,
    pub qkv_bias: bool,
    pub output_bias: bool,
    pub qk_norm: QkNorm,
    pub normalization: Normalization,
    pub epsilon: f32,
    pub qkv_clip: Option<f32>,
    pub parallel_residual: bool,
    pub mlp_bias: bool,
    pub tied_head: bool,
    pub layer_windows: Vec<Option<usize>>,
    pub layers_without_rotary: Vec<usize>,
    pub gains: Gains,
    pub layer_experts: Vec<Option<Experts>>,
}

impl Config {
    pub fn geometry(&self, profile: &ModelProfile) -> Result<Geometry> {
        let class = profile.class;
        ensure!(
            self.architectures
                .as_ref()
                .is_none_or(|names| names.as_slice() == [class]),
            "architectures {:?} do not match model_type; use a {class} checkpoint",
            self.architectures
        );
        ensure!(
            self.hidden_act == "silu",
            "hidden_act {:?} is not supported; use a {class} checkpoint declaring 'silu'",
            self.hidden_act
        );
        ensure!(
            !profile.require_head_dim || self.head_dim.is_some(),
            "head_dim is required for {class}; declare the original explicit attention head width"
        );
        let (qkv_bias, output_bias) = self.projection_biases(profile)?;
        let stablelm = profile.attention_bias == AttentionBias::ExplicitQkv;
        ensure!(
            stablelm
                || (self.use_qkv_bias.is_none()
                    && self.use_parallel_residual.is_none()
                    && self.qk_layernorm.is_none()
                    && self.layer_norm_eps.is_none()),
            "StableLM normalization, bias, and residual fields are unsupported for {class}; restore the original {class} config"
        );
        ensure!(
            !self.mlp_bias || profile.mlp_bias,
            "mlp_bias=true is unsupported; supply a bias-free {class} MLP checkpoint"
        );
        let tp = self.pretraining_tp.unwrap_or(1);
        ensure!(
            tp == 1 || (profile.pretraining_tp_is_metadata && tp > 0),
            "pretraining_tp {:?} is unsupported; supply a checkpoint declaring unsplit dense projections (pretraining_tp=1)",
            self.pretraining_tp
        );
        if let Some(limit) = self.clip_qkv {
            ensure!(
                profile.clip_qkv && limit.is_finite() && limit >= 0.,
                "clip_qkv={limit} is supported only for OLMo with a finite, nonnegative bound; restore the original attention config"
            );
        }
        for (field, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            ensure!(
                value > 0,
                "{field} must be positive, found {value}; restore the checkpoint's original dimensions"
            );
        }
        ensure!(
            self.num_hidden_layers <= 512,
            "num_hidden_layers={} exceeds this frontend's 512-layer limit; choose a supported checkpoint",
            self.num_hidden_layers
        );
        let kv_heads = self
            .num_key_value_heads
            .or(profile.default_kv_heads)
            .unwrap_or(self.num_attention_heads);
        ensure!(
            kv_heads > 0 && self.num_attention_heads.is_multiple_of(kv_heads),
            "num_key_value_heads={kv_heads} must divide num_attention_heads={}; restore the original GQA geometry",
            self.num_attention_heads
        );
        let head_dim = if let Some(width) = self.head_dim {
            width
        } else {
            ensure!(
                self.hidden_size.is_multiple_of(self.num_attention_heads),
                "hidden_size={} must divide evenly across num_attention_heads={} when head_dim is absent; restore the original head geometry",
                self.hidden_size,
                self.num_attention_heads
            );
            self.hidden_size / self.num_attention_heads
        };
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "head_dim={head_dim} must be positive and even for this rotary decoder; restore the checkpoint's head_dim"
        );
        let width = |heads: usize| {
            heads.checked_mul(head_dim).ok_or_else(|| anyhow::anyhow!(
                "{heads} heads of head_dim={head_dim} overflow the projection width; restore the original head geometry"
            ))
        };
        let query_width = width(self.num_attention_heads)?;
        ensure!(
            !stablelm || query_width == self.hidden_size,
            "{class} query width {query_width} must equal hidden_size={}; restore the original head geometry",
            self.hidden_size
        );
        let (rope_theta, rotary_width, rotary_factors) = self.rotary(profile, head_dim)?;
        let no_rope = self.layers_without_rotary(profile)?;
        let windows = self.attention_windows(profile, no_rope)?;
        Ok(Geometry {
            kv_heads,
            head_dim,
            query_width,
            kv_width: width(kv_heads)?,
            rope_theta,
            rotary_width,
            rotary_factors,
            qkv_bias,
            output_bias,
            qk_norm: profile.qk_norm,
            normalization: profile.normalization,
            epsilon: self.epsilon(profile)?,
            qkv_clip: self.clip_qkv,
            parallel_residual: self.use_parallel_residual.unwrap_or(false),
            mlp_bias: self.mlp_bias,
            tied_head: self
                .tie_word_embeddings
                .unwrap_or(profile.tied_head_by_default),
            layer_windows: windows.widths,
            layers_without_rotary: windows.layers_without_rotary,
            gains: self.gains(profile)?,
            layer_experts: self.layer_experts(profile)?,
        })
    }

    pub fn declared_dtype(&self) -> Result<Option<DataType>> {
        let parse = |field, name: &str| match name {
            "float32" => Ok(DataType::Float32),
            "float16" => Ok(DataType::Float16),
            "bfloat16" => Ok(DataType::BFloat16),
            _ => anyhow::bail!(
                "{field}={name:?} is unsupported; choose original float16, bfloat16 or explicitly declared float32 weights"
            ),
        };
        let dtype = self
            .dtype
            .as_deref()
            .map(|name| parse("dtype", name))
            .transpose()?;
        let torch_dtype = self
            .torch_dtype
            .as_deref()
            .map(|name| parse("torch_dtype", name))
            .transpose()?;
        ensure!(
            dtype.zip(torch_dtype).is_none_or(|(a, b)| a == b),
            "dtype {:?} disagrees with torch_dtype {:?}; declare the original storage dtype consistently",
            self.dtype,
            self.torch_dtype
        );
        Ok(dtype.or(torch_dtype))
    }
}
