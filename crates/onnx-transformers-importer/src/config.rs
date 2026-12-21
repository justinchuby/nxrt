use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use serde::{Deserialize, de::IgnoredAny};

/// Geometry matches the built-in bias-free dense `LlamaForCausalLM` schema.
/// Unknown fields fail closed so a config cannot silently opt into another model.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    model_type: String,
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
    pub rms_norm_eps: f32,
    rope_theta: Option<f32>,
    rope_parameters: Option<RopeParameters>,
    rope_scaling: Option<IgnoredAny>,
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    attention_bias: bool,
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
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeParameters {
    rope_type: String,
    rope_theta: f32,
}

pub(crate) struct Geometry {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub query_width: usize,
    pub kv_width: usize,
    pub rope_theta: f32,
}

impl Config {
    pub fn geometry(&self) -> Result<Geometry> {
        ensure!(
            self.model_type == "llama",
            "model_type {:?} is not supported; use a built-in dense 'llama' checkpoint (no custom code)",
            self.model_type
        );
        ensure!(
            self.architectures
                .as_ref()
                .is_none_or(|names| names.as_slice() == ["LlamaForCausalLM"]),
            "architectures {:?} are not supported; use the built-in LlamaForCausalLM checkpoint",
            self.architectures
        );
        ensure!(
            self.hidden_act == "silu",
            "hidden_act {:?} is not supported; use a SwiGLU Llama checkpoint declaring 'silu'",
            self.hidden_act
        );
        ensure!(
            !self.attention_bias,
            "attention_bias=true is unsupported; supply a bias-free Llama attention checkpoint"
        );
        ensure!(
            !self.mlp_bias,
            "mlp_bias=true is unsupported; supply a bias-free Llama MLP checkpoint"
        );
        ensure!(
            self.pretraining_tp.unwrap_or(1) == 1,
            "pretraining_tp {:?} is unsupported; supply a checkpoint declaring unsplit dense projections (pretraining_tp=1)",
            self.pretraining_tp
        );
        ensure!(
            self.rope_scaling.is_none(),
            "rope_scaling is unsupported; supply a Llama checkpoint with unscaled full-head rotary embeddings"
        );
        ensure!(
            self.partial_rotary_factor.unwrap_or(1.) == 1.,
            "partial_rotary_factor {:?} is unsupported; use a full-head RoPE checkpoint",
            self.partial_rotary_factor
        );
        ensure!(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.,
            "rms_norm_eps={} must be finite and positive; restore the original normalization epsilon",
            self.rms_norm_eps
        );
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
        let kv_heads = self.num_key_value_heads.unwrap_or(self.num_attention_heads);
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
            "head_dim={head_dim} must be positive and even for full-head RoPE; restore the checkpoint's head_dim"
        );
        let rotary = self.rope_parameters.as_ref();
        if let Some(rope) = rotary {
            ensure!(
                rope.rope_type == "default",
                "rope_parameters.rope_type={:?} is unsupported; use unscaled 'default' full-head RoPE",
                rope.rope_type
            );
            ensure!(
                self.rope_theta.is_none_or(|theta| theta == rope.rope_theta),
                "rope_theta={:?} disagrees with rope_parameters.rope_theta={}; provide consistent source configuration",
                self.rope_theta,
                rope.rope_theta
            );
        }
        let rope_theta = rotary
            .map(|rope| rope.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(10000.);
        ensure!(
            rope_theta.is_finite() && rope_theta >= 1.,
            "rope_theta={rope_theta} must be finite and at least 1 for unscaled RoPE; restore the checkpoint's original base"
        );
        let width = |heads: usize| {
            heads.checked_mul(head_dim).ok_or_else(|| anyhow::anyhow!(
                "{heads} heads of head_dim={head_dim} overflow the projection width; restore the original head geometry"
            ))
        };
        Ok(Geometry {
            kv_heads,
            head_dim,
            query_width: width(self.num_attention_heads)?,
            kv_width: width(kv_heads)?,
            rope_theta,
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
