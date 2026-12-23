//! VaultGemma uses offset RMSNorm before each sublayer, without Gemma2's output norms.
use crate::{
    config::{AttentionBias, FeedForwardPolicy, Normalization, ScorePolicy, WindowPolicy},
    registry::{DENSE_TENSOR_ROLES, ModelProfile, TensorRoles},
};

pub(crate) const PROFILE: ModelProfile = ModelProfile {
    attention_bias: AttentionBias::DeclaredAll,
    normalization: Normalization::PreOffsetRms(1.),
    windows: WindowPolicy::Periodic {
        default_width: 4096,
        default_every: 2,
    },
    scores: ScorePolicy::Softcapped {
        query_scalar: 256.,
        attention_cap: Some(50.),
        final_cap: Some(30.),
    },
    feed_forward: FeedForwardPolicy::GatedGeluTanh,
    default_kv_heads: Some(4),
    default_head_dim: Some(256),
    storage_embedding_scale: true,
    tied_head_by_default: true,
    tensor_roles: TensorRoles {
        ffn_input_norm: "pre_feedforward_layernorm",
        ..DENSE_TENSOR_ROLES
    },
    ..ModelProfile::dense("vaultgemma", "VaultGemmaForCausalLM")
};

#[cfg(test)]
mod tests {
    #[test]
    fn full_attention_override_keeps_the_vaultgemma_norm_roles() {
        let config: crate::config::Config = serde_json::from_slice(
            br#"{
            "model_type":"vaultgemma", "architectures":["VaultGemmaForCausalLM"],
            "hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
            "vocab_size":16,"max_position_embeddings":32,"rms_norm_eps":0.000001,
            "layer_types":["full_attention","sliding_attention"],"sliding_window":7
        }"#,
        )
        .unwrap();
        let geometry = config.geometry(&super::PROFILE).unwrap();
        assert_eq!(
            geometry.tensor_roles.ffn_input_norm,
            "pre_feedforward_layernorm"
        );
    }
}
