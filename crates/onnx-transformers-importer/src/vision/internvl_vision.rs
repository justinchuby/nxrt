//! InternVL's fixed training-grid, unmasked vision features.

use super::{PreparedVision, Size, VisionDefinition, VisionKind, layer_norm, square_patch_grid};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::clip::{
        AttentionWeights, ClassTokenPlacement, ClipDefinition, FfnWeights, LayerWeights, NormKind,
        NormWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("internvl_vision").with_vision(prepare);

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    image_size: Size,
    patch_size: Size,
    num_channels: usize,
    attention_bias: bool,
    use_qk_norm: bool,
    use_mask_token: bool,
    use_absolute_position_embeddings: bool,
    use_mean_pooling: bool,
    layer_norm_eps: f32,
    norm_type: String,
    hidden_act: String,
    hidden_dropout_prob: f32,
    attention_dropout: f32,
    projection_dropout: f32,
    output_hidden_states: bool,
    output_attentions: bool,
    #[serde(rename = "chunk_size_feed_forward")]
    _chunk_size_feed_forward: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "layer_scale_init_value")]
    _layer_scale_init_value: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            dtype: None,
            torch_dtype: None,
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            intermediate_size: 4096,
            image_size: Size::Scalar(448),
            patch_size: Size::Scalar(14),
            num_channels: 3,
            attention_bias: false,
            use_qk_norm: false,
            use_mask_token: false,
            use_absolute_position_embeddings: true,
            use_mean_pooling: true,
            layer_norm_eps: 1e-6,
            norm_type: "layer_norm".into(),
            hidden_act: "gelu".into(),
            hidden_dropout_prob: 0.,
            attention_dropout: 0.,
            projection_dropout: 0.,
            output_hidden_states: false,
            output_attentions: false,
            _chunk_size_feed_forward: None,
            _initializer_range: None,
            _layer_scale_init_value: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Features,
        "InternVLVisionModel has no classifier; use import_image_feature_checkpoint"
    );
    let c: Config = serde_json::from_slice(bytes)
        .context("read standalone InternVLVisionModel config.json; supply its original image and patch geometry")?;
    let activation = c.validate()?;
    let (image, patch, positions) = square_patch_grid(
        "InternVL vision",
        &c.image_size,
        &c.patch_size,
        Some(c.num_channels),
        1,
    )?;
    ensure!(
        positions
            .checked_mul(positions)
            .and_then(|n| n.checked_mul(c.num_attention_heads))
            .is_some_and(|n| n <= 64 * 1024 * 1024),
        "InternVL training grid with {positions} tokens and {} heads exceeds the dense attention bound; use a smaller original profile",
        c.num_attention_heads
    );
    Ok(Box::new(move |source| {
        Ok(VisionDefinition::Transformer(Box::new(
            c.bind(source, image, patch, positions, activation)?,
        )))
    }))
}

impl Config {
    fn validate(&self) -> Result<Activation> {
        ensure!(
            self.model_type == "internvl_vision"
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["InternVLVisionModel"]),
            "expected original internvl_vision / InternVLVisionModel config; got {:?} / {:?}",
            self.model_type,
            self.architectures
        );
        ensure!(
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?
                == Some(DataType::Float32),
            "InternVL fixed-grid feature export currently requires explicitly declared original Float32 weights"
        );
        ensure!(
            self.num_channels == 3,
            "InternVL vision expects three RGB channels; restore the original num_channels=3 configuration"
        );
        ensure!(
            !self.output_hidden_states && !self.output_attentions,
            "InternVL feature export returns final CLS and patch rows only; disable auxiliary hidden-state and attention outputs"
        );
        ensure!(
            (1..=512).contains(&self.num_hidden_layers)
                && self.num_attention_heads > 0
                && self.hidden_size > 0
                && self.hidden_size.is_multiple_of(self.num_attention_heads)
                && self
                    .hidden_size
                    .checked_mul(3)
                    .is_some_and(|n| i64::try_from(n).is_ok())
                && self.intermediate_size > 0
                && i64::try_from(self.intermediate_size).is_ok(),
            "invalid InternVL hidden_size={}, num_attention_heads={}, intermediate_size={}, num_hidden_layers={}; restore positive head-divisible dimensions",
            self.hidden_size,
            self.num_attention_heads,
            self.intermediate_size,
            self.num_hidden_layers
        );
        ensure!(
            self.layer_norm_eps.is_finite()
                && self.layer_norm_eps > 0.
                && (!self.use_qk_norm || self.layer_norm_eps == 1e-6),
            "InternVL layer_norm_eps={} must be finite and positive, and equal the original Q/K RMS epsilon 1e-6 when use_qk_norm=true",
            self.layer_norm_eps
        );
        ensure!(
            matches!(self.norm_type.as_str(), "layer_norm" | "rms_norm"),
            "InternVL norm_type={:?} is unsupported; specify layer_norm or rms_norm as in the original checkpoint",
            self.norm_type
        );
        ensure!(
            [
                self.hidden_dropout_prob,
                self.attention_dropout,
                self.projection_dropout
            ]
            .iter()
            .all(|n| (0. ..=1.).contains(n)),
            "InternVL hidden, attention and projection dropout rates must be in [0, 1]; inference disables dropout"
        );
        Ok(match self.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "quick_gelu" => Activation::QuickGelu,
            value => anyhow::bail!(
                "InternVL hidden_act={value:?} unsupported; select the original GELU MLP profile"
            ),
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        image: usize,
        patch: usize,
        positions: usize,
        activation: Activation,
    ) -> Result<ClipDefinition> {
        const STEM: &str = "embeddings.patch_embeddings.projection";
        ensure!(
            source.tensors().count() <= 16_384,
            "InternVL vision exceeds the 16384-tensor admission limit"
        );
        let weight = format!("{STEM}.weight");
        let mut roles = Roles::new(source, &weight, Some(DataType::Float32))?;
        let (h, m) = (self.hidden_size, self.intermediate_size);
        let patch_weight = roles.take(&weight, &[h, 3, patch, patch])?;
        let patch_bias = roles.take(&format!("{STEM}.bias"), &[h])?;
        let class_token =
            ClassTokenPlacement::Prefix(roles.take("embeddings.cls_token", &[1, 1, h])?);
        if self.use_mask_token {
            // This feature route implements the source's omitted bool_masked_pos.
            roles.take_parameter("embeddings.mask_token", &[1, 1, h])?;
        }
        let positions = if self.use_absolute_position_embeddings {
            PositionEmbeddingKind::Table1D {
                key: roles.take("embeddings.position_embeddings", &[1, positions, h])?,
                resize_2d: false,
            }
        } else {
            PositionEmbeddingKind::None
        };
        let post_norm = (!self.use_mean_pooling)
            .then(|| layer_norm(&mut roles, "layernorm", h))
            .transpose()?;
        let norm = |roles: &mut Roles<'_>, stem: &str| {
            if self.norm_type == "rms_norm" {
                rms(roles, stem, h)
            } else {
                layer_norm(roles, stem, h)
            }
        };
        let mut layers = Vec::with_capacity(self.num_hidden_layers);
        for i in 0..self.num_hidden_layers {
            let key = |role: &str| format!("encoder.layer.{i}.{role}");
            layers.push(LayerWeights {
                norm1: norm(&mut roles, &key("layernorm_before"))?,
                attention: AttentionWeights::Separate {
                    query: roles.linear(&key("attention.q_proj"), h, h, self.attention_bias)?,
                    key: roles.linear(&key("attention.k_proj"), h, h, self.attention_bias)?,
                    value: roles.linear(&key("attention.v_proj"), h, h, self.attention_bias)?,
                },
                q_norm: self
                    .use_qk_norm
                    .then(|| rms(&mut roles, &key("attention.q_norm"), h))
                    .transpose()?,
                k_norm: self
                    .use_qk_norm
                    .then(|| rms(&mut roles, &key("attention.k_norm"), h))
                    .transpose()?,
                attention_output: roles.linear(&key("attention.projection_layer"), h, h, true)?,
                attention_post_norm: None,
                ffn_post_norm: None,
                ls1: Some(roles.take(&key("lambda_1"), &[h])?),
                norm2: norm(&mut roles, &key("layernorm_after"))?,
                ffn: FfnWeights::TwoLayer {
                    up: roles.linear(&key("mlp.fc1"), m, h, true)?,
                    down: roles.linear(&key("mlp.fc2"), h, m, true)?,
                    activation,
                },
                ls2: Some(roles.take(&key("lambda_2"), &[h])?),
            });
        }
        ensure!(
            roles.source.is_empty(),
            "unexpected InternVL vision tensor {:?}; use original unprefixed tower weights",
            roles.source.keys().next()
        );
        Ok(ClipDefinition {
            bounds: BTreeMap::new(),
            normalize_values: false,
            image_size: image,
            patch_size: patch,
            hidden: h,
            heads: self.num_attention_heads,
            feed_forward: m,
            epsilon: self.layer_norm_eps,
            projector_epsilon: self.layer_norm_eps,
            input_scale_bias: None,
            kq_scale: None,
            feature_tap: None,
            feature_layers: vec![],
            patch_weight,
            patch_weight_temporal: None,
            patch_bias: Some(patch_bias),
            class_token,
            positions,
            rotary: VisionRotary::None,
            pre_norm: None,
            post_norm,
            layers,
            projector: VisionProjector::EncoderTokens,
            declared_projection: None,
            tensors: roles.bindings,
            allowed_extra_prefixes: vec![],
            row_break: None,
        })
    }
}

fn rms(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<NormWeights> {
    Ok(NormWeights {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: None,
        kind: NormKind::RmsNorm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qk_normalization_cannot_reuse_a_different_block_epsilon() {
        let bytes = br#"{"model_type":"internvl_vision","dtype":"float32","use_qk_norm":true,"layer_norm_eps":0.001}"#;
        let c: Config = serde_json::from_slice(bytes).unwrap();
        assert!(
            c.validate()
                .err()
                .unwrap()
                .to_string()
                .contains("Q/K RMS epsilon")
        );
    }
}
