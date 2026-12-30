mod attention;
mod normalization;
mod rotary;
mod routing;

use crate::registry::{ModelProfile, TensorRoles};
use anyhow::{Context, Result, ensure};
use attention::WindowPattern;
use nxrt_ir::DataType;
use nxrt_mobius::models::dense::{RotaryFactors, RotaryLayout};
use rotary::{RopeConfig, RopeParameters};
use serde::{Deserialize, Deserializer, de::IgnoredAny};
use std::{collections::BTreeMap, num::NonZeroUsize};

pub(crate) fn checkpoint_metadata_field(name: &str) -> bool {
    matches!(
        name,
        "_name_or_path"
            | "initializer_range"
            | "initializer_factor"
            | "transformers_version"
            | "attention_dropout"
            | "dropout"
            | "bos_token_id"
            | "pad_token_id"
            | "sep_token_id"
            | "return_dict"
            | "decoder_start_token_id"
            | "cross_attention_hidden_size"
            | "id2label"
            | "label2id"
            | "problem_type"
            | "finetuning_task"
            | "tokenizer_class"
            | "prefix"
            | "tie_encoder_decoder"
            | "tie_word_embeddings"
            | "torchscript"
            | "task_specific_params"
            | "max_length"
            | "min_length"
            | "bad_words_ids"
            | "diversity_penalty"
            | "do_sample"
            | "early_stopping"
            | "length_penalty"
            | "encoder_no_repeat_ngram_size"
            | "no_repeat_ngram_size"
            | "num_beam_groups"
            | "num_beams"
            | "num_return_sequences"
            | "output_scores"
            | "remove_invalid_values"
            | "forced_bos_token_id"
            | "forced_eos_token_id"
            | "repetition_penalty"
            | "return_dict_in_generate"
            | "temperature"
            | "top_k"
            | "top_p"
    )
}

pub(super) fn label_rows(
    model: &str,
    declared: Option<usize>,
    id2label: Option<&BTreeMap<usize, String>>,
    label2id: Option<&BTreeMap<String, usize>>,
) -> Result<usize> {
    let labels = declared
        .or_else(|| id2label.map(BTreeMap::len))
        .unwrap_or(2);
    ensure!(
        labels > 0
            && i64::try_from(labels).is_ok()
            && id2label.is_none_or(|map| map.keys().copied().eq(0..labels))
            && label2id.is_none_or(|map| map.iter().all(|(name, &id)| {
                id < labels && id2label.is_none_or(|reverse| reverse.get(&id) == Some(name))
            })),
        "{model} label metadata must describe {labels} positive contiguous classifier rows; restore the original label indices"
    );
    Ok(labels)
}

pub(crate) use attention::{
    AttentionBias, ClipQkv, QkNorm, ScoreGeometry, ScorePolicy, WindowPolicy,
};
pub(crate) use normalization::{AffineEpsilon, Gains, Normalization};
pub(crate) use rotary::{RopeLayers, RopePolicy};
pub(crate) use routing::{ExpertLayout, ExpertPolicy, Experts, SharedExpertLayout};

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
    use_qk_norm: Option<bool>,
    qk_norm: Option<bool>,
    post_norm: Option<bool>,
    #[serde(default, deserialize_with = "present_nullable")]
    logit_scale: Option<Option<f32>>,
    head_dim: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    original_max_position_embeddings: Option<NonZeroUsize>,
    hidden_act: Option<String>,
    hidden_activation: Option<String>,
    use_bidirectional_attention: Option<bool>,
    rms_norm_eps: Option<f32>,
    layer_norm_eps: Option<f32>,
    #[serde(alias = "norm_eps")]
    norm_epsilon: Option<f32>,
    norm_type: Option<String>,
    mlp_type: Option<String>,
    clip_qkv: Option<f32>,
    rope_theta: Option<f64>,
    rope_parameters: Option<RopeConfig>,
    rope_scaling: Option<RopeParameters>,
    rope_local_base_freq: Option<f64>,
    partial_rotary_factor: Option<f64>,
    no_rope_layers: Option<Vec<u8>>,
    no_rope_layer_interval: Option<usize>,
    attention_bias: Option<bool>,
    attention_out_bias: Option<bool>,
    qkv_bias: Option<bool>,
    use_bias: Option<bool>,
    use_qkv_bias: Option<bool>,
    use_parallel_residual: Option<bool>,
    qk_layernorm: Option<bool>,
    use_sliding_window: Option<bool>,
    #[serde(default, deserialize_with = "present_nullable")]
    sliding_window: Option<Option<usize>>,
    max_window_layers: Option<usize>,
    sliding_window_pattern: Option<WindowPattern>,
    layer_types: Option<Vec<String>>,
    embedding_multiplier: Option<f32>,
    residual_multiplier: Option<f32>,
    logits_scaling: Option<f32>,
    attention_multiplier: Option<f32>,
    query_pre_attn_scalar: Option<f32>,
    #[serde(default, deserialize_with = "present_nullable")]
    attn_logit_softcapping: Option<Option<f32>>,
    #[serde(default, deserialize_with = "present_nullable")]
    final_logit_softcapping: Option<Option<f32>>,
    cache_implementation: Option<String>,
    num_local_experts: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    #[serde(default, deserialize_with = "present_nullable")]
    shared_intermediate_size: Option<Option<usize>>,
    shared_expert_intermediate_size: Option<usize>,
    decoder_sparse_step: Option<usize>,
    mlp_only_layers: Option<Vec<usize>>,
    norm_topk_prob: Option<bool>,
    output_router_logits: Option<bool>,
    router_aux_loss_coef: Option<f32>,
    router_jitter_noise: Option<f32>,
    mlp_bias: Option<bool>,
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
    #[serde(rename = "residual_dropout")]
    _residual_dropout: Option<IgnoredAny>,
    #[serde(rename = "embedding_dropout")]
    _embedding_dropout: Option<IgnoredAny>,
    #[serde(rename = "embd_pdrop")]
    _embd_pdrop: Option<IgnoredAny>,
    #[serde(rename = "resid_pdrop")]
    _resid_pdrop: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
}

fn present_nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> Result<Option<Option<T>>, D::Error> {
    Option::deserialize(input).map(Some)
}

pub(crate) struct Geometry {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub query_width: usize,
    pub kv_width: usize,
    pub rope_theta: f64,
    pub rope_scale: f32,
    pub rotary_cos_sin_scale: f32,
    pub local_rope: Option<(f64, f32)>,
    pub rotary_width: usize,
    pub rotary_factors: RotaryFactors,
    pub rotary_layout: RotaryLayout,
    pub qkv_bias: bool,
    pub output_bias: bool,
    pub qk_norm: QkNorm,
    pub normalization: Normalization,
    pub epsilon: f32,
    pub qkv_clip: Option<f32>,
    pub qkv_clip_after_qk_norm: bool,
    pub parallel_residual: bool,
    pub mlp_bias: bool,
    pub feed_forward: FeedForwardPolicy,
    pub tensor_roles: TensorRoles,
    pub tied_head: bool,
    pub layer_windows: Vec<Option<usize>>,
    pub layers_without_rotary: Vec<usize>,
    pub gains: Gains,
    pub scores: ScoreGeometry,
    pub layer_experts: Vec<Option<Experts>>,
}

#[derive(Clone, Copy)]
pub(crate) enum FeedForwardPolicy {
    GatedSilu,
    GatedGeluTanh,
    PlainGeluTanh {
        activation_name: &'static str,
        up: &'static str,
        down: &'static str,
    },
    PlainReluSquared,
    XIelu,
}

#[derive(Clone, Copy)]
pub(crate) enum MlpBias {
    Forbidden,
    Declared,
    Required,
    FollowAttention,
}

#[derive(Clone, Copy)]
pub(crate) enum ResidualPolicy {
    Sequential,
    Declared,
    ParallelShared,
}

impl FeedForwardPolicy {
    fn activation_name(self) -> &'static str {
        match self {
            Self::GatedSilu => "silu",
            Self::GatedGeluTanh => "gelu_pytorch_tanh",
            Self::PlainGeluTanh {
                activation_name, ..
            } => activation_name,
            Self::PlainReluSquared => "relu2",
            Self::XIelu => "xielu",
        }
    }

    pub(crate) fn activation(self) -> nxrt_mobius::nn::Activation {
        match self {
            // xIELU binds its own per-layer coefficients, not the model-wide activation.
            Self::GatedSilu | Self::XIelu => nxrt_mobius::nn::Activation::Silu,
            Self::PlainReluSquared => nxrt_mobius::nn::Activation::ReluSquared,
            Self::GatedGeluTanh | Self::PlainGeluTanh { .. } => {
                nxrt_mobius::nn::Activation::GeluTanh
            }
        }
    }

    pub(crate) fn plain_roles(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::PlainGeluTanh { up, down, .. } => Some((up, down)),
            Self::PlainReluSquared => Some(("mlp.up_proj", "mlp.down_proj")),
            _ => None,
        }
    }
}

impl Config {
    pub fn geometry(&self, profile: &ModelProfile) -> Result<Geometry> {
        self.geometry_for_class(profile, profile.class)
    }
    pub(super) fn qwen3_features(&self) -> Result<Geometry> {
        ensure!(
            self._model_type == "qwen3"
                && self.architectures.is_some()
                && self.tie_word_embeddings == Some(true),
            "expected a tied Qwen3Model checkpoint"
        );
        self.geometry_for_class(
            crate::registry::built_in("qwen3").context("missing Qwen3 profile")?,
            "Qwen3Model",
        )
    }
    fn geometry_for_class(&self, profile: &ModelProfile, class: &'static str) -> Result<Geometry> {
        if profile.admits_legacy_pre_norm_flags {
            ensure!(
                self.qk_norm != Some(false) && self.post_norm != Some(true),
                "{class} requires pre-RMSNorm and per-head Q/K RMSNorm; restore the original post_norm=false and qk_norm=true flags"
            );
        } else {
            ensure!(
                self.qk_norm.is_none() && self.post_norm.is_none(),
                "qk_norm and post_norm are not part of {class}; restore its original normalization config"
            );
        }
        let qk_norm = match profile.qk_norm {
            QkNorm::PerHeadLayer => {
                if self.use_qk_norm.unwrap_or(false) {
                    QkNorm::PerHeadLayer
                } else {
                    QkNorm::None
                }
            }
            kind => {
                ensure!(
                    self.use_qk_norm.is_none(),
                    "use_qk_norm is not part of {class}; restore its original attention normalization declaration"
                );
                kind
            }
        };
        ensure!(
            self.architectures
                .as_ref()
                .is_none_or(|names| names.as_slice() == [class]),
            "architectures {:?} do not match model_type; use a {class} checkpoint",
            self.architectures
        );
        let activation = profile.feed_forward.activation_name();
        let legacy_tanh = matches!(profile.feed_forward, FeedForwardPolicy::GatedGeluTanh);
        let default_activation = legacy_tanh || profile.default_hidden_act;
        ensure!(
            self.hidden_act
                .as_deref()
                .map_or(default_activation, |value| {
                    value == activation || (legacy_tanh && value == "gelu")
                }),
            "hidden_act {:?} is not supported; use a {class} checkpoint declaring {activation:?}",
            self.hidden_act
        );
        ensure!(
            self.hidden_activation
                .as_deref()
                .is_none_or(|value| legacy_tanh && value == activation),
            "hidden_activation {:?} is unsupported for {class}; restore the original {activation:?} activation config",
            self.hidden_activation
        );
        ensure!(
            !self.use_bidirectional_attention.unwrap_or(false),
            "use_bidirectional_attention=true is incompatible with {class} causal export; use a causal checkpoint"
        );
        ensure!(
            self.cache_implementation
                .as_deref()
                .is_none_or(
                    |value| matches!(profile.windows, WindowPolicy::Periodic { .. })
                        && value == "hybrid"
                ),
            "cache_implementation {:?} is unsupported for {class}; export the admitted logical KV profile",
            self.cache_implementation
        );
        ensure!(
            !profile.require_head_dim || self.head_dim.is_some(),
            "head_dim is required for {class}; declare the original explicit attention head width"
        );
        let (qkv_bias, output_bias) = self.projection_biases(profile)?;
        let stablelm = profile.attention_bias == AttentionBias::ExplicitQkv;
        let unified_bias = profile.attention_bias == AttentionBias::Unified;
        ensure!(
            unified_bias || self.use_bias.is_none(),
            "use_bias is not supported for {class}; restore its original projection bias configuration"
        );
        if matches!(
            profile.feed_forward,
            FeedForwardPolicy::PlainGeluTanh { .. }
        ) {
            ensure!(
                self.mlp_type
                    .as_deref()
                    .is_none_or(|value| value == "default"),
                "mlp_type {:?} is unsupported for {class}; use the original default feed-forward sublayer",
                self.mlp_type
            );
        } else {
            ensure!(
                self.mlp_type.is_none(),
                "mlp_type is not part of {class}; restore the original config"
            );
        }
        if matches!(
            profile.normalization,
            Normalization::PreAffineLayer(AffineEpsilon::NormEpsilon)
                | Normalization::PreOffsetLayer {
                    epsilon: AffineEpsilon::NormEpsilon,
                    ..
                }
        ) {
            ensure!(
                self.norm_type
                    .as_deref()
                    .is_none_or(|value| value == "layer_norm"),
                "norm_type {:?} is unsupported for {class}; use the original affine layer_norm sublayer",
                self.norm_type
            );
        } else {
            ensure!(
                self.norm_type.is_none() && self.norm_epsilon.is_none(),
                "norm_epsilon and norm_type are not part of {class}; restore the original normalization config"
            );
        }
        ensure!(
            stablelm || self.use_qkv_bias.is_none(),
            "use_qkv_bias is not supported for {class}; restore its original attention bias config"
        );
        ensure!(
            matches!(
                profile.normalization,
                Normalization::PreAffineLayer(AffineEpsilon::LayerNormEps)
                    | Normalization::PreScaleLayer(AffineEpsilon::LayerNormEps)
            ) || self.layer_norm_eps.is_none(),
            "layer_norm_eps is not part of {class}; restore the original normalization config"
        );
        ensure!(
            profile.admits_qk_layernorm_flag || self.qk_layernorm.is_none(),
            "qk_layernorm is not part of {class}; restore the original normalization config"
        );
        ensure!(
            !self.qk_layernorm.unwrap_or(false),
            "qk_layernorm=true for {class} requires individual per-head or shared Q/K norm weights, which are not supported; supply a profile without Q/K LayerNorm"
        );
        let parallel_residual = match profile.residual {
            ResidualPolicy::Declared => self.use_parallel_residual.unwrap_or(false),
            ResidualPolicy::Sequential | ResidualPolicy::ParallelShared => {
                ensure!(
                    self.use_parallel_residual.is_none(),
                    "use_parallel_residual is not part of {class}; restore its fixed residual topology"
                );
                matches!(profile.residual, ResidualPolicy::ParallelShared)
            }
        };
        let mlp_bias = match profile.mlp_bias {
            MlpBias::Forbidden => {
                ensure!(
                    !self.mlp_bias.unwrap_or(false),
                    "mlp_bias=true is unsupported; supply a bias-free {class} MLP checkpoint"
                );
                false
            }
            MlpBias::Declared => self.mlp_bias.unwrap_or(false),
            MlpBias::Required => {
                ensure!(
                    self.mlp_bias != Some(false),
                    "mlp_bias=false conflicts with the required MLP biases for {class}; restore the original config and biases"
                );
                true
            }
            MlpBias::FollowAttention => {
                ensure!(
                    self.mlp_bias.is_none_or(|value| value == qkv_bias),
                    "mlp_bias conflicts with use_bias for {class}; declare one consistent bias policy"
                );
                qkv_bias
            }
        };
        let tp = self.pretraining_tp.unwrap_or(1);
        ensure!(
            tp == 1 || (profile.pretraining_tp_is_metadata && tp > 0),
            "pretraining_tp {:?} is unsupported; supply a checkpoint declaring unsplit dense projections (pretraining_tp=1)",
            self.pretraining_tp
        );
        if let Some(limit) = self.clip_qkv {
            ensure!(
                profile.clip_qkv != ClipQkv::Forbidden && limit.is_finite() && limit >= 0.,
                "clip_qkv={limit} requires a supported finite, nonnegative bound for {class}; restore the original attention config"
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
        let head_dim = if let Some(width) = self.head_dim.or(profile.default_head_dim) {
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
        let rotary = self.rotary(profile, head_dim)?;
        let no_rope = self.layers_without_rotary(profile)?;
        let windows = self.attention_windows(profile, no_rope)?;
        Ok(Geometry {
            kv_heads,
            head_dim,
            query_width,
            kv_width: width(kv_heads)?,
            rope_theta: rotary.base,
            rope_scale: rotary.scale,
            rotary_cos_sin_scale: rotary.cos_sin_scale,
            local_rope: rotary.local,
            rotary_width: rotary.width,
            rotary_factors: rotary.factors,
            qkv_bias,
            output_bias,
            qk_norm,
            rotary_layout: profile.rotary_layout,
            normalization: profile.normalization,
            epsilon: self.epsilon(profile)?,
            qkv_clip: self.clip_qkv,
            qkv_clip_after_qk_norm: self.clip_qkv.is_some()
                && profile.clip_qkv == ClipQkv::AfterNorm,
            parallel_residual,
            mlp_bias,
            feed_forward: profile.feed_forward,
            tensor_roles: profile.tensor_roles,
            tied_head: self
                .tie_word_embeddings
                .unwrap_or(profile.tied_head_by_default),
            layer_windows: windows.widths,
            layers_without_rotary: windows.layers_without_rotary,
            gains: self.gains(profile)?,
            scores: self.scores(profile)?,
            layer_experts: self.layer_experts(profile)?,
        })
    }

    pub fn declared_dtype(&self) -> Result<Option<DataType>> {
        declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())
    }
}

pub(super) fn declared_dtype(
    dtype_name: Option<&str>,
    torch_dtype_name: Option<&str>,
) -> Result<Option<DataType>> {
    let parse = |field, name: &str| match name {
        "float32" => Ok(DataType::Float32),
        "float16" => Ok(DataType::Float16),
        "bfloat16" => Ok(DataType::BFloat16),
        _ => anyhow::bail!(
            "{field}={name:?} is unsupported; choose original float16, bfloat16 or explicitly declared float32 weights"
        ),
    };
    let dtype = dtype_name.map(|name| parse("dtype", name)).transpose()?;
    let torch_dtype = torch_dtype_name
        .map(|name| parse("torch_dtype", name))
        .transpose()?;
    ensure!(
        dtype.zip(torch_dtype).is_none_or(|(a, b)| a == b),
        "dtype {dtype_name:?} disagrees with torch_dtype {torch_dtype_name:?}; declare the original storage dtype consistently"
    );
    Ok(dtype.or(torch_dtype))
}
