use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::models::dense::{RotaryFactors, WavelengthRamp};
use serde::{Deserialize, Deserializer, de::IgnoredAny};
use std::num::NonZeroUsize;

#[derive(Clone, Copy)]
pub(crate) enum Architecture {
    Exaone4,
    Granite,
    Llama,
    Mistral,
    Mixtral,
    Olmo,
    Olmo2,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    StableLm,
}

impl Architecture {
    pub fn from_model_type(name: &str) -> Option<Self> {
        match name {
            "exaone4" => Some(Self::Exaone4),
            "granite" => Some(Self::Granite),
            "llama" => Some(Self::Llama),
            "mistral" => Some(Self::Mistral),
            "mixtral" => Some(Self::Mixtral),
            "olmo" => Some(Self::Olmo),
            "olmo2" => Some(Self::Olmo2),
            "qwen2" => Some(Self::Qwen2),
            "qwen3" => Some(Self::Qwen3),
            "qwen3_moe" => Some(Self::Qwen3Moe),
            "stablelm" => Some(Self::StableLm),
            _ => None,
        }
    }

    pub fn class(self) -> &'static str {
        match self {
            Self::Exaone4 => "Exaone4ForCausalLM",
            Self::Granite => "GraniteForCausalLM",
            Self::Llama => "LlamaForCausalLM",
            Self::Mistral => "MistralForCausalLM",
            Self::Mixtral => "MixtralForCausalLM",
            Self::Olmo => "OlmoForCausalLM",
            Self::Olmo2 => "Olmo2ForCausalLM",
            Self::Qwen2 => "Qwen2ForCausalLM",
            Self::Qwen3 => "Qwen3ForCausalLM",
            Self::Qwen3Moe => "Qwen3MoeForCausalLM",
            Self::StableLm => "StableLmForCausalLM",
        }
    }
}

/// Unknown fields fail closed so a config cannot silently opt into another model.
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
    #[serde(default)]
    pub tie_word_embeddings: bool,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeParameters {
    #[serde(alias = "type")]
    rope_type: String,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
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
    pub layer_windows: Vec<Option<usize>>,
    pub layers_without_rotary: Vec<usize>,
    pub gains: Gains,
    pub layer_experts: Vec<Option<Experts>>,
}

pub(crate) enum QkNorm {
    None,
    PerHead,
    FullProjection,
}

pub(crate) enum Normalization {
    PreRms,
    PostRms,
    PreLayerWithoutAffine,
    PreAffineLayer,
}

#[derive(Clone, Copy)]
pub(crate) struct Experts {
    pub count: usize,
    pub selected: usize,
    pub intermediate: usize,
    pub renormalize: bool,
}

pub(crate) struct Gains {
    pub embedding: f32,
    pub residual: f32,
    pub logits: f32,
    pub attention: Option<f32>,
}

impl Config {
    fn rotary_factors(&self, architecture: Architecture) -> Result<RotaryFactors> {
        let (field, params) = match (&self.rope_parameters, &self.rope_scaling) {
            (Some(_), Some(_)) => anyhow::bail!(
                "config declares both rope_parameters and rope_scaling; keep one original rotary declaration"
            ),
            (Some(params), None) => ("rope_parameters", params),
            (None, Some(params)) => ("rope_scaling", params),
            (None, None) => return Ok(RotaryFactors::None),
        };
        match params.rope_type.as_str() {
            "default" if field == "rope_parameters" => {
                ensure!(
                    params.factor.is_none()
                        && params.low_freq_factor.is_none()
                        && params.high_freq_factor.is_none()
                        && params.original_max_position_embeddings.is_none(),
                    "{field}.rope_type='default' cannot use scaling fields; restore the original rotary declaration"
                );
                Ok(RotaryFactors::None)
            }
            "llama3" if matches!(architecture, Architecture::Llama | Architecture::Exaone4) => {
                let context = params.original_max_position_embeddings.with_context(|| {
                    format!("{field}.original_max_position_embeddings is required for llama3 RoPE; declare the original pretraining context")
                })?;
                ensure!(
                    context.get() <= self.max_position_embeddings,
                    "{field}.original_max_position_embeddings={context} exceeds max_position_embeddings={}; restore the original context lengths",
                    self.max_position_embeddings
                );
                let required = |value: Option<f64>, name| {
                    value.with_context(|| format!("{field}.{name} is required for llama3 RoPE; restore the original frequency scaling parameters"))
                };
                Ok(RotaryFactors::WavelengthRamp(
                    WavelengthRamp::new(
                        context,
                        required(params.low_freq_factor, "low_freq_factor")?,
                        required(params.high_freq_factor, "high_freq_factor")?,
                        required(params.factor, "factor")?,
                    )
                    .with_context(|| format!("resolve {field} for llama3 RoPE"))?,
                ))
            }
            rope_type => anyhow::bail!(
                "{field}.rope_type={rope_type:?} is unsupported for {}; use admitted default or Llama 3 RoPE parameters",
                architecture.class()
            ),
        }
    }

    fn layer_experts(&self, architecture: Architecture) -> Result<Vec<Option<Experts>>> {
        let class = architecture.class();
        let qwen_fields = self.num_experts.is_some()
            || self.moe_intermediate_size.is_some()
            || self.decoder_sparse_step.is_some()
            || self.mlp_only_layers.is_some()
            || self.norm_topk_prob.is_some();
        let mixtral_fields = self.num_local_experts.is_some() || self.router_jitter_noise.is_some();
        let mut schedule = vec![None; self.num_hidden_layers];
        let (expert_field, count, selected, intermediate, renormalize, step, dense_layers) =
            match architecture {
                Architecture::Mixtral => {
                    ensure!(
                        !qwen_fields,
                        "Qwen expert fields are unsupported for {class}; restore num_local_experts and the original Mixtral routing config"
                    );
                    (
                        "num_local_experts",
                        self.num_local_experts.unwrap_or(8),
                        self.num_experts_per_tok.unwrap_or(2),
                        self.intermediate_size,
                        true,
                        1,
                        &[][..],
                    )
                }
                Architecture::Qwen3Moe => {
                    ensure!(
                        !mixtral_fields,
                        "Mixtral expert fields are unsupported for {class}; restore num_experts and the original Qwen3 MoE routing config"
                    );
                    (
                        "num_experts",
                        self.num_experts.unwrap_or(128),
                        self.num_experts_per_tok.unwrap_or(8),
                        self.moe_intermediate_size.unwrap_or(768),
                        self.norm_topk_prob.unwrap_or(false),
                        self.decoder_sparse_step.unwrap_or(1),
                        self.mlp_only_layers.as_deref().unwrap_or(&[]),
                    )
                }
                _ => {
                    ensure!(
                        !qwen_fields
                            && !mixtral_fields
                            && self.num_experts_per_tok.is_none()
                            && self.output_router_logits.is_none()
                            && self.router_aux_loss_coef.is_none(),
                        "expert/router fields are unsupported for {class}; restore a dense config without expert settings"
                    );
                    return Ok(schedule);
                }
            };
        ensure!(
            !self.output_router_logits.unwrap_or(false),
            "output_router_logits=true is unsupported for the {class} inference signature; request logits and KV only"
        );
        ensure!(
            step > 0,
            "decoder_sparse_step=0 is invalid for {class}; declare a positive interval"
        );
        let mut dense = vec![false; self.num_hidden_layers];
        for &index in dense_layers {
            ensure!(
                index < dense.len() && !dense[index],
                "mlp_only_layers contains invalid or repeated layer {index} for {class}; declare each dense layer once within num_hidden_layers"
            );
            dense[index] = true;
        }
        if count == 0 && matches!(architecture, Architecture::Qwen3Moe) {
            return Ok(schedule);
        }
        ensure!(
            selected > 0 && selected <= count && i64::try_from(count).is_ok(),
            "{class} num_experts_per_tok={selected} must be positive and at most {expert_field}={count}; restore the original router geometry"
        );
        ensure!(
            intermediate > 0,
            "{class} expert intermediate width must be positive; restore the original expert projection geometry"
        );
        let experts = Some(Experts {
            count,
            selected,
            intermediate,
            renormalize,
        });
        for (index, slot) in schedule.iter_mut().enumerate() {
            if !dense[index] && (index + 1).is_multiple_of(step) {
                *slot = experts;
            }
        }
        Ok(schedule)
    }

    fn gains(&self, architecture: Architecture) -> Result<Gains> {
        let fields = [
            ("embedding_multiplier", self.embedding_multiplier),
            ("residual_multiplier", self.residual_multiplier),
            ("logits_scaling", self.logits_scaling),
            ("attention_multiplier", self.attention_multiplier),
        ];
        let granite = matches!(architecture, Architecture::Granite);
        for (field, value) in fields {
            if let Some(value) = value {
                ensure!(
                    granite,
                    "{field} is not part of {}; restore the original config without Granite scaling fields",
                    architecture.class()
                );
                ensure!(
                    value.is_finite(),
                    "{field}={value} is not finite; declare the original finite Granite coefficient"
                );
            }
        }
        let divisor = self.logits_scaling.unwrap_or(1.);
        let logits = divisor.recip();
        ensure!(
            divisor != 0. && logits.is_finite(),
            "logits_scaling={divisor} must have a finite Float32 reciprocal; restore the original nonzero Granite divisor"
        );
        Ok(Gains {
            embedding: self.embedding_multiplier.unwrap_or(1.),
            residual: self.residual_multiplier.unwrap_or(1.),
            logits,
            attention: granite.then(|| self.attention_multiplier.unwrap_or(1.)),
        })
    }

    fn layer_windows(&self, architecture: Architecture) -> Result<Vec<Option<usize>>> {
        let class = architecture.class();
        let configured_window = self.sliding_window.flatten();
        let window = |width: usize| {
            ensure!(
                width > 0 && i64::try_from(width).is_ok(),
                "sliding_window={width} is invalid for {class}; declare a positive window width representable in ONNX"
            );
            Ok(width)
        };
        match architecture {
            Architecture::Exaone4 => {
                ensure!(
                    self.use_sliding_window.is_none() && self.max_window_layers.is_none(),
                    "{class} does not use Qwen sliding-window fields; declare the original sliding_window and layer_types"
                );
                let width = self.sliding_window.context(
                    "sliding_window is missing for EXAONE 4; declare a positive width or null for all-rotary full attention",
                )?;
                let width = width.map(window).transpose()?;
                let layers = self.declared_layer_windows(class, |index| {
                    width.with_context(|| format!(
                        "layer_types[{index}]=sliding_attention for {class} requires a positive sliding_window"
                    ))
                })?;
                if width.is_some() {
                    return layers.context(
                        "EXAONE 4 with a sliding_window requires explicit layer_types; export the resolved layer schedule",
                    );
                }
                Ok(layers.unwrap_or_else(|| vec![None; self.num_hidden_layers]))
            }
            Architecture::Granite
            | Architecture::Llama
            | Architecture::Olmo
            | Architecture::Olmo2
            | Architecture::StableLm => {
                ensure!(
                    self.use_sliding_window.is_none()
                        && self.sliding_window.is_none()
                        && self.max_window_layers.is_none()
                        && self.layer_types.is_none(),
                    "sliding-window fields and layer_types are unsupported for {class}; supply the original dense full-attention config"
                );
                Ok(vec![None; self.num_hidden_layers])
            }
            Architecture::Mistral | Architecture::Mixtral => {
                ensure!(
                    self.use_sliding_window.is_none()
                        && self.max_window_layers.is_none()
                        && self.layer_types.is_none(),
                    "{class} expects one sliding_window for all layers, not a layer schedule; use the original config"
                );
                let width = if matches!(architecture, Architecture::Mistral) {
                    self.sliding_window.ok_or_else(|| {
                        anyhow::anyhow!(
                            "sliding_window is missing for {class}; declare the original window width or null for full attention"
                        )
                    })?
                } else {
                    configured_window
                };
                Ok(vec![width.map(window).transpose()?; self.num_hidden_layers])
            }
            Architecture::Qwen3Moe => {
                ensure!(
                    self.layer_types.is_none(),
                    "layer_types is unsupported for {class}; use the original global Qwen3 MoE attention config"
                );
                let width = if self.use_sliding_window.unwrap_or(false) {
                    self.sliding_window
                        .unwrap_or(Some(4096))
                        .map(window)
                        .transpose()?
                } else {
                    None
                };
                Ok(vec![width; self.num_hidden_layers])
            }
            Architecture::Qwen2 | Architecture::Qwen3 => {
                let enabled = self.use_sliding_window.unwrap_or(false);
                let layers = self.declared_layer_windows(class, |index| {
                    ensure!(
                        enabled,
                        "layer_types[{index}]=sliding_attention for {class} requires use_sliding_window=true; restore the resolved source config"
                    );
                    let width = configured_window.with_context(|| format!(
                        "layer_types[{index}]=sliding_attention for {class} requires sliding_window; declare the original positive window width"
                    ))?;
                    window(width)
                })?;
                match layers {
                    Some(layers) => Ok(layers),
                    None if !enabled => Ok(vec![None; self.num_hidden_layers]),
                    None => anyhow::bail!(
                        "use_sliding_window=true for {class} requires explicit layer_types; export the resolved per-layer full_attention/sliding_attention schedule"
                    ),
                }
            }
        }
    }

    fn declared_layer_windows(
        &self,
        class: &str,
        window: impl Fn(usize) -> Result<usize>,
    ) -> Result<Option<Vec<Option<usize>>>> {
        let Some(layers) = &self.layer_types else {
            return Ok(None);
        };
        ensure!(
            layers.len() == self.num_hidden_layers,
            "layer_types has {} entries for {} {class} layers; declare one attention type per layer",
            layers.len(),
            self.num_hidden_layers
        );
        layers
            .iter()
            .enumerate()
            .map(|(index, layer)| match layer.as_str() {
                "full_attention" => Ok(None),
                "sliding_attention" => window(index).map(Some),
                _ => anyhow::bail!(
                    "layer_types[{index}]={layer:?} is unsupported for {class}; use full_attention or sliding_attention"
                ),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    pub fn geometry(&self, architecture: Architecture) -> Result<Geometry> {
        let class = architecture.class();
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
        let all_attention_bias = self.attention_bias.unwrap_or(false);
        let (qkv_bias, output_bias, qk_norm) = match architecture {
            Architecture::Exaone4 => {
                ensure!(
                    !all_attention_bias,
                    "attention_bias=true is unsupported; supply a bias-free {class} attention checkpoint"
                );
                (false, false, QkNorm::PerHead)
            }
            Architecture::Granite | Architecture::Olmo => {
                (all_attention_bias, all_attention_bias, QkNorm::None)
            }
            Architecture::Olmo2 => (
                all_attention_bias,
                all_attention_bias,
                QkNorm::FullProjection,
            ),
            Architecture::Llama | Architecture::Mistral | Architecture::Mixtral => {
                ensure!(
                    !all_attention_bias,
                    "attention_bias=true is unsupported; supply a bias-free {class} attention checkpoint"
                );
                (false, false, QkNorm::None)
            }
            Architecture::Qwen2 => {
                ensure!(
                    self.attention_bias != Some(false),
                    "attention_bias=false conflicts with Qwen2's required Q/K/V biases; supply the original Qwen2 config and bias tensors"
                );
                (true, false, QkNorm::None)
            }
            Architecture::Qwen3 => {
                ensure!(
                    self.head_dim.is_some(),
                    "head_dim is required for Qwen3; declare the original explicit attention head width"
                );
                (all_attention_bias, all_attention_bias, QkNorm::PerHead)
            }
            Architecture::Qwen3Moe => (all_attention_bias, all_attention_bias, QkNorm::PerHead),
            Architecture::StableLm => {
                ensure!(
                    self.attention_bias.is_none(),
                    "attention_bias is not used by {class}; declare Q/K/V biases with use_qkv_bias"
                );
                ensure!(
                    !self.qk_layernorm.unwrap_or(false),
                    "qk_layernorm=true for {class} requires individual per-head Q/K norm weights, which are not supported; supply a profile without Q/K LayerNorm"
                );
                (self.use_qkv_bias.unwrap_or(false), false, QkNorm::None)
            }
        };
        ensure!(
            matches!(architecture, Architecture::Exaone4) || self.sliding_window_pattern.is_none(),
            "sliding_window_pattern is not part of {class}; restore its original attention config"
        );
        let stablelm = matches!(architecture, Architecture::StableLm);
        ensure!(
            stablelm
                || (self.use_qkv_bias.is_none()
                    && self.use_parallel_residual.is_none()
                    && self.qk_layernorm.is_none()
                    && self.layer_norm_eps.is_none()),
            "StableLM normalization, bias, and residual fields are unsupported for {class}; restore the original {class} config"
        );
        ensure!(
            !self.mlp_bias || matches!(architecture, Architecture::Granite),
            "mlp_bias=true is unsupported; supply a bias-free {class} MLP checkpoint"
        );
        ensure!(
            self.pretraining_tp.unwrap_or(1) == 1,
            "pretraining_tp {:?} is unsupported; supply a checkpoint declaring unsplit dense projections (pretraining_tp=1)",
            self.pretraining_tp
        );
        let rotary_factors = self.rotary_factors(architecture)?;
        let (normalization, epsilon) = if matches!(architecture, Architecture::Olmo) {
            ensure!(
                self.rms_norm_eps.is_none(),
                "{class} uses non-affine LayerNorm with epsilon 1e-5; remove rms_norm_eps from the original OLMo profile"
            );
            (Normalization::PreLayerWithoutAffine, 1e-5)
        } else if stablelm {
            ensure!(
                self.rms_norm_eps.is_none(),
                "{class} uses affine LayerNorm; declare layer_norm_eps instead of rms_norm_eps"
            );
            let epsilon = self.layer_norm_eps.unwrap_or(1e-5);
            ensure!(
                epsilon.is_finite() && epsilon > 0.,
                "layer_norm_eps={epsilon} must be finite and positive; restore the original LayerNorm epsilon"
            );
            (Normalization::PreAffineLayer, epsilon)
        } else {
            let epsilon = self.rms_norm_eps.ok_or_else(|| {
                anyhow::anyhow!(
                    "rms_norm_eps is missing for {class}; declare the original RMSNorm epsilon"
                )
            })?;
            ensure!(
                epsilon.is_finite() && epsilon > 0.,
                "rms_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
            );
            let placement = if matches!(architecture, Architecture::Olmo2 | Architecture::Exaone4) {
                Normalization::PostRms
            } else {
                Normalization::PreRms
            };
            (placement, epsilon)
        };
        if let Some(limit) = self.clip_qkv {
            ensure!(
                matches!(architecture, Architecture::Olmo) && limit.is_finite() && limit >= 0.,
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
        let kv_heads = self.num_key_value_heads.unwrap_or(match architecture {
            Architecture::Mistral | Architecture::Mixtral => 8,
            Architecture::Qwen3Moe => 4,
            Architecture::StableLm | Architecture::Exaone4 => 32,
            _ => self.num_attention_heads,
        });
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
        let rotary = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let nested_theta = rotary.and_then(|rope| rope.rope_theta);
        if let Some(theta) = nested_theta {
            ensure!(
                self.rope_theta.is_none_or(|top| top == theta),
                "rope_theta={:?} disagrees with rope_parameters.rope_theta={}; provide consistent source configuration",
                self.rope_theta,
                theta
            );
        }
        let rope_theta = nested_theta.or(self.rope_theta).unwrap_or(10000.);
        ensure!(
            rope_theta.is_finite() && rope_theta >= 1.,
            "rope_theta={rope_theta} must be finite and at least 1 for unscaled RoPE; restore the checkpoint's original base"
        );
        let width = |heads: usize| {
            heads.checked_mul(head_dim).ok_or_else(|| anyhow::anyhow!(
                "{heads} heads of head_dim={head_dim} overflow the projection width; restore the original head geometry"
            ))
        };
        let nested_factor = rotary.and_then(|rope| rope.partial_rotary_factor);
        ensure!(
            self.partial_rotary_factor
                .zip(nested_factor)
                .is_none_or(|(a, b)| a == b),
            "partial_rotary_factor disagrees with rope_parameters.partial_rotary_factor; provide consistent source configuration"
        );
        let factor = nested_factor
            .or(self.partial_rotary_factor)
            .unwrap_or(if stablelm { 0.25 } else { 1. });
        ensure!(
            factor.is_finite() && factor > 0. && factor <= 1. && (stablelm || factor == 1.),
            "partial_rotary_factor={factor} is unsupported for {class}; supply the original admitted rotary geometry"
        );
        let rotary_width = if factor == 1. {
            head_dim
        } else {
            (head_dim as f64 * factor) as usize
        };
        ensure!(
            rotary_width > 0 && rotary_width.is_multiple_of(2),
            "partial_rotary_factor={factor} and head_dim={head_dim} give rotary width {rotary_width}; supply an even, nonzero rotating prefix"
        );
        let query_width = width(self.num_attention_heads)?;
        ensure!(
            !stablelm || query_width == self.hidden_size,
            "{class} query width {query_width} must equal hidden_size={}; restore the original head geometry",
            self.hidden_size
        );
        let layer_windows = self.layer_windows(architecture)?;
        let layers_without_rotary = if matches!(architecture, Architecture::Exaone4)
            && self.sliding_window.flatten().is_some()
        {
            layer_windows
                .iter()
                .enumerate()
                .filter_map(|(i, window)| window.is_none().then_some(i))
                .collect()
        } else {
            Vec::new()
        };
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
            qk_norm,
            normalization,
            epsilon,
            qkv_clip: self.clip_qkv,
            parallel_residual: self.use_parallel_residual.unwrap_or(false),
            mlp_bias: self.mlp_bias,
            layer_windows,
            layers_without_rotary,
            gains: self.gains(architecture)?,
            layer_experts: self.layer_experts(architecture)?,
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
