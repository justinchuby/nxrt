use super::Config;
use crate::registry::ModelProfile;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::models::dense::{RotaryFactors, WavelengthRamp, YarnCorrectionRange};
use serde::Deserialize;
use std::num::NonZeroUsize;

#[derive(Clone, Copy)]
pub(crate) enum RopePolicy {
    Default,
    DefaultWithTrainingContext,
    Yarn,
    WavelengthRamp,
    Partial {
        default: f64,
    },
    GlobalLocal {
        global: f64,
        local: f64,
        full_yarn: bool,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum RopeLayers {
    All,
    /// Rotary follows the resolved sliding layers, not a second source schedule.
    SlidingOnly,
    PeriodicNoPe {
        default_every: usize,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RopeParameters {
    rope_type: Option<String>,
    #[serde(rename = "type")]
    legacy_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
    attention_factor: Option<f32>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    truncate: Option<bool>,
}

impl RopeParameters {
    fn kind(&self, field: &str) -> Result<&str> {
        let current = self.rope_type.as_deref();
        let legacy = self.legacy_type.as_deref();
        ensure!(
            current.zip(legacy).is_none_or(|(a, b)| a == b),
            "{field}.rope_type and legacy type disagree ({current:?} vs {legacy:?}); restore the original rotary declaration"
        );
        current
            .or(legacy)
            .with_context(|| format!("{field} requires rope_type or its legacy spelling type"))
    }

    fn has_yarn_fields(&self) -> bool {
        self.attention_factor.is_some()
            || self.beta_fast.is_some()
            || self.beta_slow.is_some()
            || self.mscale.is_some()
            || self.mscale_all_dim.is_some()
            || self.truncate.is_some()
    }
}
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum RopeConfig {
    Flat(RopeParameters),
    ByAttention(AttentionRope),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AttentionRope {
    full_attention: Option<RopeParameters>,
    sliding_attention: Option<RopeParameters>,
}

pub(super) struct RotaryGeometry {
    pub base: f64,
    pub scale: f32,
    pub width: usize,
    pub factors: RotaryFactors,
    pub cos_sin_scale: f32,
    pub local: Option<(f64, f32)>,
}

impl Config {
    pub(super) fn layers_without_rotary(&self, profile: &ModelProfile) -> Result<Vec<usize>> {
        let RopeLayers::PeriodicNoPe { default_every } = profile.rope_layers else {
            ensure!(
                self.no_rope_layers.is_none() && self.no_rope_layer_interval.is_none(),
                "per-layer NoPE fields are not supported for {}; restore its original rotary config",
                profile.class
            );
            return Ok(Vec::new());
        };
        if let Some(layers) = &self.no_rope_layers {
            ensure!(
                layers.len() == self.num_hidden_layers && layers.iter().all(|&flag| flag <= 1),
                "no_rope_layers must contain {} flags (0 skips RoPE, 1 uses RoPE); restore the original layer schedule",
                self.num_hidden_layers
            );
            return Ok(layers
                .iter()
                .enumerate()
                .filter_map(|(i, &flag)| (flag == 0).then_some(i))
                .collect());
        }
        let every = self.no_rope_layer_interval.unwrap_or(default_every);
        ensure!(
            every > 0,
            "no_rope_layer_interval=0 is invalid; declare a positive interval or explicit no_rope_layers"
        );
        Ok((0..self.num_hidden_layers)
            .filter(|&i| (i + 1).is_multiple_of(every))
            .collect())
    }

    fn flat_rope(&self) -> Result<Option<(&'static str, &RopeParameters)>> {
        match (&self.rope_parameters, &self.rope_scaling) {
            (Some(_), Some(_)) => anyhow::bail!(
                "config declares both rope_parameters and rope_scaling; keep one original rotary declaration"
            ),
            (Some(RopeConfig::Flat(params)), None) => Ok(Some(("rope_parameters", params))),
            (Some(RopeConfig::ByAttention(_)), None) => anyhow::bail!(
                "per-attention rope_parameters are not supported for this profile; restore the original flat rotary config"
            ),
            (None, Some(params)) => Ok(Some(("rope_scaling", params))),
            (None, None) => Ok(None),
        }
    }

    fn rotary_factors(
        &self,
        profile: &ModelProfile,
        spec: Option<(&str, &RopeParameters)>,
    ) -> Result<RotaryFactors> {
        let Some((field, params)) = spec else {
            return Ok(RotaryFactors::None);
        };
        ensure!(
            !params.has_yarn_fields(),
            "YaRN fields are unsupported in {field} for {}; restore the original flat rotary config",
            profile.class
        );
        match params.kind(field)? {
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
            "llama3" if matches!(profile.rope, RopePolicy::WavelengthRamp) => {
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
                profile.class
            ),
        }
    }

    pub(super) fn rotary(&self, profile: &ModelProfile, head_dim: usize) -> Result<RotaryGeometry> {
        ensure!(
            self.original_max_position_embeddings.is_none()
                || matches!(profile.rope, RopePolicy::DefaultWithTrainingContext),
            "top-level original_max_position_embeddings is not part of {}; restore its original rotary configuration",
            profile.class
        );
        if let RopePolicy::GlobalLocal {
            global,
            local,
            full_yarn,
        } = profile.rope
        {
            return self.global_local_rotary(global, local, head_dim, full_yarn);
        }
        ensure!(
            self.rope_local_base_freq.is_none(),
            "rope_local_base_freq is not part of {}; restore its original rotary configuration",
            profile.class
        );
        let spec = self.flat_rope()?;
        let rotary = spec.map(|(_, params)| params);
        let nested_theta = rotary.and_then(|rope| rope.rope_theta);
        if let Some(theta) = nested_theta {
            ensure!(
                self.rope_theta.is_none_or(|top| top == theta),
                "rope_theta={:?} disagrees with rope_parameters.rope_theta={theta}; provide consistent source configuration",
                self.rope_theta
            );
        }
        let theta = nested_theta
            .or(self.rope_theta)
            .unwrap_or(profile.default_rope_base);
        ensure!(
            theta.is_finite() && theta >= 1.,
            "rope_theta={theta} must be finite and at least 1 for RoPE; restore the checkpoint's original base"
        );
        let nested_factor = rotary.and_then(|rope| rope.partial_rotary_factor);
        ensure!(
            self.partial_rotary_factor
                .zip(nested_factor)
                .is_none_or(|(a, b)| a == b),
            "partial_rotary_factor disagrees with rope_parameters.partial_rotary_factor; provide consistent source configuration"
        );
        let default = match profile.rope {
            RopePolicy::Partial { default } => default,
            _ => 1.,
        };
        let factor = nested_factor
            .or(self.partial_rotary_factor)
            .unwrap_or(default);
        ensure!(
            factor.is_finite()
                && factor > 0.
                && factor <= 1.
                && (matches!(profile.rope, RopePolicy::Partial { .. }) || factor == 1.),
            "partial_rotary_factor={factor} is unsupported for {}; supply the original admitted rotary geometry",
            profile.class
        );
        let width = if factor == 1. {
            head_dim
        } else {
            (head_dim as f64 * factor) as usize
        };
        ensure!(
            width > 0 && width.is_multiple_of(2),
            "partial_rotary_factor={factor} and head_dim={head_dim} give rotary width {width}; supply an even, nonzero rotating prefix"
        );
        let (scale, factors, cos_sin_scale) = match spec {
            Some((field, params))
                if params.kind(field)? == "yarn" && matches!(profile.rope, RopePolicy::Yarn) =>
            {
                self.yarn(field, params, theta)?
            }
            _ => (1., self.rotary_factors(profile, spec)?, 1.),
        };
        Ok(RotaryGeometry {
            base: theta,
            scale,
            width,
            factors,
            cos_sin_scale,
            local: None,
        })
    }

    fn yarn(
        &self,
        field: &str,
        params: &RopeParameters,
        base: f64,
    ) -> Result<(f32, RotaryFactors, f32)> {
        let context = params.original_max_position_embeddings.with_context(|| {
            format!("{field}.original_max_position_embeddings is required for YaRN")
        })?;
        ensure!(
            context.get() <= self.max_position_embeddings
                && base > 1.
                && params.low_freq_factor.is_none()
                && params.high_freq_factor.is_none(),
            "{field} YaRN requires a base greater than 1, original context no larger than max_position_embeddings, and no wavelength ramp"
        );
        let factor = params
            .factor
            .with_context(|| format!("{field}.factor is required for YaRN"))?;
        let beta_fast = params.beta_fast.unwrap_or(32.);
        let beta_slow = params.beta_slow.unwrap_or(1.);
        let mscale = params.mscale.unwrap_or(0.);
        let mscale_all_dim = params.mscale_all_dim.unwrap_or(0.);
        let gain = |multiplier| 1. + 0.1 * multiplier * factor.ln();
        let amplitude = params.attention_factor.unwrap_or_else(|| {
            if mscale != 0. && mscale_all_dim != 0. {
                (gain(mscale) / gain(mscale_all_dim)) as f32
            } else {
                gain(1.) as f32
            }
        });
        ensure!(
            factor >= 1.
                && (factor as f32).is_finite()
                && beta_fast.is_finite()
                && beta_slow.is_finite()
                && beta_fast >= beta_slow
                && beta_slow > 0.
                && mscale.is_finite()
                && mscale >= 0.
                && mscale_all_dim.is_finite()
                && mscale_all_dim >= 0.
                && amplitude.is_finite()
                && amplitude > 0.
                && params.truncate != Some(false),
            "{field} YaRN requires finite factor >= 1, beta_fast >= beta_slow > 0, nonnegative mscale values, positive attention_factor, and truncated correction bounds"
        );
        Ok((
            factor as f32,
            RotaryFactors::Yarn {
                orig_ctx: context.get(),
                beta_fast,
                beta_slow,
                correction_range: YarnCorrectionRange::RotaryFeatures,
            },
            amplitude,
        ))
    }

    fn global_local_rotary(
        &self,
        global: f64,
        local: f64,
        width: usize,
        full_yarn: bool,
    ) -> Result<RotaryGeometry> {
        ensure!(
            self.partial_rotary_factor.is_none_or(|factor| factor == 1.),
            "partial_rotary_factor is unsupported for dual rotary profiles; use the full head width"
        );
        let (full, sliding) = match (&self.rope_parameters, &self.rope_scaling) {
            (None, full) => (full.as_ref(), None),
            (Some(RopeConfig::ByAttention(params)), None) => (
                params.full_attention.as_ref(),
                params.sliding_attention.as_ref(),
            ),
            _ => anyhow::bail!(
                "declare either legacy rope_scaling or per-attention rope_parameters with full_attention and sliding_attention"
            ),
        };
        let regime = |field,
                      params: Option<&RopeParameters>,
                      legacy: Option<f64>,
                      default,
                      allow_yarn| {
            let theta = params.and_then(|p| p.rope_theta);
            ensure!(
                legacy.zip(theta).is_none_or(|(a, b)| a == b),
                "{field}.rope_theta conflicts with the legacy rotary base; restore the original profile"
            );
            let base = theta.or(legacy).unwrap_or(default);
            ensure!(
                base.is_finite() && base >= 1.,
                "{field}.rope_theta={base} must be finite and at least 1"
            );
            let Some(params) = params else {
                return Ok((base, 1., RotaryFactors::None, 1.));
            };
            ensure!(
                params
                    .partial_rotary_factor
                    .is_none_or(|factor| factor == 1.)
                    && params.low_freq_factor.is_none()
                    && params.high_freq_factor.is_none(),
                "{field} requires full-width rotary and does not use a wavelength ramp"
            );
            let kind = params.kind(field)?;
            if kind == "yarn" && allow_yarn {
                let (factor, factors, amplitude) = self.yarn(field, params, base)?;
                return Ok((base, factor, factors, amplitude));
            }
            ensure!(
                !params.has_yarn_fields() && params.original_max_position_embeddings.is_none(),
                "{field} has YaRN fields without an admitted YaRN rotary policy"
            );
            match kind {
                "default" if params.factor.is_none() => Ok((base, 1., RotaryFactors::None, 1.)),
                "linear" => {
                    let factor = params
                        .factor
                        .with_context(|| format!("{field}.factor is required for linear RoPE"))?
                        as f32;
                    ensure!(
                        factor.is_finite() && factor >= 1.,
                        "{field}.factor={factor} must be finite and at least 1 for linear RoPE"
                    );
                    Ok((base, factor, RotaryFactors::None, 1.))
                }
                kind => anyhow::bail!(
                    "{field}.rope_type={kind:?} is unsupported with these values; use default or linear RoPE"
                ),
            }
        };
        let (base, scale, factors, cos_sin_scale) =
            regime("full_attention", full, self.rope_theta, global, full_yarn)?;
        let (local_base, local_scale, _, _) = regime(
            "sliding_attention",
            sliding,
            self.rope_local_base_freq,
            local,
            false,
        )?;
        Ok(RotaryGeometry {
            base,
            scale,
            width,
            factors,
            cos_sin_scale,
            local: Some((local_base, local_scale)),
        })
    }
}
