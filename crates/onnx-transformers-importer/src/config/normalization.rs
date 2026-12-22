use super::Config;
use crate::registry::ModelProfile;
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy)]
pub(crate) enum Normalization {
    PreRms,
    PreOffsetRms(f32),
    SandwichRms {
        offset: Option<f32>,
        post_attention: &'static str,
        pre_ffn: &'static str,
        post_ffn: &'static str,
    },
    PostRms,
    PreLayerWithoutAffine,
    PreAffineLayer(AffineEpsilon),
    PreScaleLayer(AffineEpsilon),
    PreOffsetLayer {
        epsilon: AffineEpsilon,
        offset: f32,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum AffineEpsilon {
    LayerNormEps,
    NormEpsilon,
}

pub(crate) struct Gains {
    pub embedding: f32,
    pub residual: f32,
    pub logits: f32,
    pub attention: Option<f32>,
    pub round_embedding_gain_to_storage: bool,
}

impl Config {
    pub(super) fn epsilon(&self, profile: &ModelProfile) -> Result<f32> {
        let class = profile.class;
        match profile.normalization {
            Normalization::PreLayerWithoutAffine => {
                ensure!(
                    self.rms_norm_eps.is_none(),
                    "{class} uses non-affine LayerNorm with epsilon 1e-5; remove rms_norm_eps from the original OLMo profile"
                );
                Ok(1e-5)
            }
            Normalization::PreAffineLayer(source)
            | Normalization::PreScaleLayer(source)
            | Normalization::PreOffsetLayer {
                epsilon: source, ..
            } => {
                let (field, epsilon) = match source {
                    AffineEpsilon::LayerNormEps => ("layer_norm_eps", self.layer_norm_eps),
                    AffineEpsilon::NormEpsilon => ("norm_epsilon", self.norm_epsilon),
                };
                ensure!(
                    self.rms_norm_eps.is_none(),
                    "{class} uses affine LayerNorm; declare {field} instead of rms_norm_eps"
                );
                let epsilon = epsilon.unwrap_or(1e-5);
                ensure!(
                    epsilon.is_finite() && epsilon > 0.,
                    "{field}={epsilon} must be finite and positive; restore the original LayerNorm epsilon"
                );
                Ok(epsilon)
            }
            Normalization::PreRms
            | Normalization::PreOffsetRms(_)
            | Normalization::SandwichRms { .. }
            | Normalization::PostRms => {
                let epsilon = self.rms_norm_eps.with_context(|| {
                    format!(
                        "rms_norm_eps is missing for {class}; declare the original RMSNorm epsilon"
                    )
                })?;
                ensure!(
                    epsilon.is_finite() && epsilon > 0.,
                    "rms_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
                );
                Ok(epsilon)
            }
        }
    }

    pub(super) fn gains(&self, profile: &ModelProfile) -> Result<Gains> {
        let fields = [
            ("embedding_multiplier", self.embedding_multiplier),
            ("residual_multiplier", self.residual_multiplier),
            ("logits_scaling", self.logits_scaling),
            ("attention_multiplier", self.attention_multiplier),
        ];
        for (field, value) in fields {
            if let Some(value) = value {
                ensure!(
                    profile.granite_gains,
                    "{field} is not part of {}; restore the original config without Granite scaling fields",
                    profile.class
                );
                ensure!(
                    value.is_finite(),
                    "{field}={value} is not finite; declare the original finite Granite coefficient"
                );
            }
        }
        let divisor = self.logits_scaling.unwrap_or(1.);
        let reciprocal = divisor.recip();
        ensure!(
            divisor != 0. && reciprocal.is_finite(),
            "logits_scaling={divisor} must have a finite Float32 reciprocal; restore the original nonzero Granite divisor"
        );
        let logits = match (profile.default_logit_scale, self.logit_scale) {
            (None, None) => reciprocal,
            (Some(default), None) => default,
            (Some(_), Some(Some(scale))) if scale.is_finite() => scale,
            (Some(_), Some(_)) => anyhow::bail!(
                "logit_scale must be a finite number; restore the original {} coefficient",
                profile.class
            ),
            (None, Some(_)) => anyhow::bail!(
                "logit_scale is not part of {}; restore the original checkpoint configuration",
                profile.class
            ),
        };
        Ok(Gains {
            embedding: if profile.storage_embedding_scale {
                (self.hidden_size as f64).sqrt() as f32
            } else {
                self.embedding_multiplier.unwrap_or(1.)
            },
            residual: self.residual_multiplier.unwrap_or(1.),
            logits,
            attention: profile
                .granite_gains
                .then(|| self.attention_multiplier.unwrap_or(1.)),
            round_embedding_gain_to_storage: profile.storage_embedding_scale,
        })
    }
}
