use super::Config;
use crate::registry::ModelProfile;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::models::dense::{RotaryFactors, WavelengthRamp};
use serde::Deserialize;
use std::num::NonZeroUsize;

#[derive(Clone, Copy)]
pub(crate) enum RopePolicy {
    Default,
    WavelengthRamp,
    Partial { default: f64 },
}

#[derive(Clone, Copy)]
pub(crate) enum RopeLayers {
    All,
    PeriodicNoPe { default_every: usize },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RopeParameters {
    #[serde(alias = "type")]
    rope_type: String,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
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

    fn rotary_factors(&self, profile: &ModelProfile) -> Result<RotaryFactors> {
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

    pub(super) fn rotary(
        &self,
        profile: &ModelProfile,
        head_dim: usize,
    ) -> Result<(f64, usize, RotaryFactors)> {
        let factors = self.rotary_factors(profile)?;
        let rotary = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let nested_theta = rotary.and_then(|rope| rope.rope_theta);
        if let Some(theta) = nested_theta {
            ensure!(
                self.rope_theta.is_none_or(|top| top == theta),
                "rope_theta={:?} disagrees with rope_parameters.rope_theta={theta}; provide consistent source configuration",
                self.rope_theta
            );
        }
        let theta = nested_theta.or(self.rope_theta).unwrap_or(10000.);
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
        Ok((theta, width, factors))
    }
}
