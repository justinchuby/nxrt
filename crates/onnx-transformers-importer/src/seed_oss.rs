//! Seed-OSS has independently configured Q/K/V and attention-output biases.
use crate::{
    config::{AttentionBias, MlpBias, RopePolicy},
    registry::ModelProfile,
};

pub(crate) const PROFILE: ModelProfile = ModelProfile {
    attention_bias: AttentionBias::Independent {
        qkv_default: true,
        out_default: false,
    },
    mlp_bias: MlpBias::Declared,
    require_head_dim: true,
    default_hidden_act: true,
    pretraining_tp_is_metadata: true,
    rope: RopePolicy::WavelengthRamp,
    ..ModelProfile::dense("seed_oss", "SeedOssForCausalLM")
};

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn resolves_independent_output_bias_with_explicit_wider_query_projection() {
        let config: crate::config::Config = serde_json::from_value(json!({
            "model_type":"seed_oss", "architectures":["SeedOssForCausalLM"],
            "hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,
            "vocab_size":16,"max_position_embeddings":32,"rms_norm_eps":0.000001,
            "attention_bias":false,"attention_out_bias":true,"mlp_bias":true
        }))
        .unwrap();
        let geometry = config.geometry(&super::PROFILE).unwrap();
        assert_eq!(geometry.query_width, 16);
        assert_eq!(geometry.kv_width, 8);
        assert!(!geometry.qkv_bias);
        assert!(geometry.output_bias);
        assert!(geometry.mlp_bias);
    }

    #[test]
    fn legacy_nominal_rope_scaling_cannot_declare_a_scale_factor() {
        let config: crate::config::Config = serde_json::from_value(json!({
            "model_type":"seed_oss", "architectures":["SeedOssForCausalLM"],
            "hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,
            "vocab_size":16,"max_position_embeddings":32,"rms_norm_eps":0.000001,
            "rope_scaling":{"rope_type":"default","factor":2.0}
        }))
        .unwrap();
        let err = config.geometry(&super::PROFILE).err().unwrap();
        assert!(err.to_string().contains("cannot use scaling fields"));
    }
}
