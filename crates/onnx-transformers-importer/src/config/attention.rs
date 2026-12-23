use super::Config;
use super::rotary::RopeLayers;
use crate::registry::ModelProfile;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionBias {
    Forbidden,
    DeclaredAll,
    DeclaredQkv {
        default: bool,
    },
    Independent {
        qkv_default: bool,
        out_default: bool,
    },
    QkvBiasField,
    RequiredQkv,
    RequiredAll,
    ExplicitQkv,
    Unified,
}

#[derive(Clone, Copy)]
pub(crate) enum QkNorm {
    None,
    PerHead,
    PerHeadOffset(f32),
    FullProjection,
    PerHeadLayer,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClipQkv {
    Forbidden,
    BeforeNorm,
    AfterNorm,
}

#[derive(Clone, Copy)]
pub(crate) enum WindowPolicy {
    Full,
    Uniform {
        required: bool,
    },
    OptInGlobal,
    OptInPerLayer {
        derive_for_nope: bool,
    },
    LocalRope,
    Periodic {
        default_width: usize,
        default_every: usize,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum WindowPattern {
    Count(usize),
    Named(String),
}

#[derive(Clone, Copy)]
pub(crate) enum ScorePolicy {
    Default,
    Softcapped {
        query_scalar: f32,
        attention_cap: Option<f32>,
        final_cap: Option<f32>,
    },
}

pub(crate) struct ScoreGeometry {
    pub scale: Option<f32>,
    pub attention_cap: Option<f32>,
    pub final_cap: Option<f32>,
}

pub(super) struct WindowSchedule {
    pub widths: Vec<Option<usize>>,
    pub layers_without_rotary: Vec<usize>,
}

impl Config {
    pub(super) fn scores(&self, profile: &ModelProfile) -> Result<ScoreGeometry> {
        let class = profile.class;
        match profile.scores {
            ScorePolicy::Default => {
                ensure!(
                    self.query_pre_attn_scalar.is_none()
                        && self.attn_logit_softcapping.is_none()
                        && self.final_logit_softcapping.is_none(),
                    "query_pre_attn_scalar and logit soft caps are not supported for {class}; restore its original attention config"
                );
                Ok(ScoreGeometry {
                    scale: None,
                    attention_cap: None,
                    final_cap: None,
                })
            }
            ScorePolicy::Softcapped {
                query_scalar,
                attention_cap,
                final_cap,
            } => {
                let query = self.query_pre_attn_scalar.unwrap_or(query_scalar);
                ensure!(
                    query.is_finite() && query > 0.,
                    "query_pre_attn_scalar={query} must be finite and positive; restore the original attention scale"
                );
                let cap = |value: Option<Option<f32>>, default, field| {
                    let value = value.unwrap_or(default);
                    ensure!(
                        value.is_none_or(|cap| cap.is_finite() && cap > 0.),
                        "{field}={value:?} must be finite and positive, or null to disable the cap"
                    );
                    Ok(value)
                };
                Ok(ScoreGeometry {
                    scale: Some(query.sqrt().recip()),
                    attention_cap: cap(
                        self.attn_logit_softcapping,
                        attention_cap,
                        "attn_logit_softcapping",
                    )?,
                    final_cap: cap(
                        self.final_logit_softcapping,
                        final_cap,
                        "final_logit_softcapping",
                    )?,
                })
            }
        }
    }

    pub(super) fn projection_biases(&self, profile: &ModelProfile) -> Result<(bool, bool)> {
        let class = profile.class;
        let all_attention_bias = self.attention_bias.unwrap_or(false);
        ensure!(
            profile.attention_bias == AttentionBias::QkvBiasField || self.qkv_bias.is_none(),
            "qkv_bias is not part of {class}; restore its original attention config"
        );
        ensure!(
            matches!(profile.attention_bias, AttentionBias::Independent { .. })
                || self.attention_out_bias.is_none(),
            "attention_out_bias is not part of {class}; restore its original attention config"
        );
        Ok(match profile.attention_bias {
            AttentionBias::Forbidden => {
                ensure!(
                    !all_attention_bias,
                    "attention_bias=true is unsupported; supply a bias-free {class} attention checkpoint"
                );
                (false, false)
            }
            AttentionBias::DeclaredAll => (all_attention_bias, all_attention_bias),
            AttentionBias::DeclaredQkv { default } => {
                (self.attention_bias.unwrap_or(default), false)
            }
            AttentionBias::Independent {
                qkv_default,
                out_default,
            } => (
                self.attention_bias.unwrap_or(qkv_default),
                self.attention_out_bias.unwrap_or(out_default),
            ),
            AttentionBias::QkvBiasField => {
                ensure!(
                    self.attention_bias.is_none(),
                    "attention_bias is not used by {class}; declare its Q/K/V biases with qkv_bias"
                );
                (self.qkv_bias.unwrap_or(true), false)
            }
            AttentionBias::Unified => {
                ensure!(
                    self.attention_bias.is_none(),
                    "attention_bias is not used by {class}; declare projection biases with use_bias"
                );
                let bias = self.use_bias.unwrap_or(true);
                (bias, bias)
            }
            AttentionBias::RequiredQkv => {
                ensure!(
                    self.attention_bias != Some(false),
                    "attention_bias=false conflicts with Qwen2's required Q/K/V biases; supply the original Qwen2 config and bias tensors"
                );
                (true, false)
            }
            AttentionBias::RequiredAll => {
                ensure!(
                    self.attention_bias != Some(false),
                    "attention_bias=false conflicts with the required projection biases for {class}; restore the original config and biases"
                );
                (true, true)
            }
            AttentionBias::ExplicitQkv => {
                ensure!(
                    self.attention_bias.is_none(),
                    "attention_bias is not used by {class}; declare Q/K/V biases with use_qkv_bias"
                );
                (self.use_qkv_bias.unwrap_or(false), false)
            }
        })
    }

    pub(super) fn attention_windows(
        &self,
        profile: &ModelProfile,
        no_rope: Vec<usize>,
    ) -> Result<WindowSchedule> {
        let class = profile.class;
        let configured_window = self.sliding_window.flatten();
        ensure!(
            matches!(
                profile.windows,
                WindowPolicy::LocalRope | WindowPolicy::Periodic { .. }
            ) || self.sliding_window_pattern.is_none(),
            "sliding_window_pattern is not part of {class}; restore its original attention config"
        );
        let window = |width: usize| {
            ensure!(
                width > 0 && i64::try_from(width).is_ok(),
                "sliding_window={width} is invalid for {class}; declare a positive window width representable in ONNX"
            );
            Ok(width)
        };
        let widths = match profile.windows {
            WindowPolicy::Periodic {
                default_width,
                default_every,
            } => {
                ensure!(
                    self.use_sliding_window.is_none() && self.max_window_layers.is_none(),
                    "{class} does not use Qwen sliding-window fields; declare sliding_window and layer_types"
                );
                let width = self
                    .sliding_window
                    .unwrap_or(Some(default_width))
                    .map(window)
                    .transpose()?;
                let sliding = |index| {
                    width.with_context(|| format!(
                    "layer {index} uses sliding_attention for {class}; declare a positive sliding_window"
                ))
                };
                if let Some(widths) = self.declared_layer_windows(class, sliding)? {
                    widths
                } else {
                    let every = match &self.sliding_window_pattern {
                        None => default_every,
                        Some(WindowPattern::Count(every)) => *every,
                        Some(WindowPattern::Named(name)) => anyhow::bail!(
                            "sliding_window_pattern={name:?} is unsupported for {class}; declare a positive interval or explicit layer_types"
                        ),
                    };
                    ensure!(
                        every > 0,
                        "sliding_window_pattern=0 for {class}; declare a positive interval or explicit layer_types"
                    );
                    (0..self.num_hidden_layers)
                        .map(|index| {
                            if !(index + 1).is_multiple_of(every) {
                                sliding(index).map(Some)
                            } else {
                                Ok(None)
                            }
                        })
                        .collect::<Result<Vec<_>>>()?
                }
            }
            WindowPolicy::LocalRope => {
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
                    layers.context(
                        "EXAONE 4 with a sliding_window requires explicit layer_types; export the resolved layer schedule",
                    )?
                } else {
                    layers.unwrap_or_else(|| vec![None; self.num_hidden_layers])
                }
            }
            WindowPolicy::Full => {
                ensure!(
                    self.use_sliding_window.is_none()
                        && self.sliding_window.is_none()
                        && self.max_window_layers.is_none()
                        && self.layer_types.is_none(),
                    "sliding-window fields and layer_types are unsupported for {class}; supply the original dense full-attention config"
                );
                vec![None; self.num_hidden_layers]
            }
            WindowPolicy::Uniform { required } => {
                ensure!(
                    self.use_sliding_window.is_none()
                        && self.max_window_layers.is_none()
                        && self.layer_types.is_none(),
                    "{class} expects one sliding_window for all layers, not a layer schedule; use the original config"
                );
                let width = if required {
                    self.sliding_window.with_context(|| format!(
                        "sliding_window is missing for {class}; declare the original window width or null for full attention"
                    ))?
                } else {
                    configured_window
                };
                vec![width.map(window).transpose()?; self.num_hidden_layers]
            }
            WindowPolicy::OptInGlobal => {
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
                vec![width; self.num_hidden_layers]
            }
            WindowPolicy::OptInPerLayer { derive_for_nope } => {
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
                    Some(layers) => layers,
                    None if !enabled => vec![None; self.num_hidden_layers],
                    None if derive_for_nope => {
                        let width = configured_window.map(window).transpose()?;
                        let mut widths = vec![None; self.num_hidden_layers];
                        for &index in &no_rope {
                            widths[index] = width;
                        }
                        widths
                    }
                    None => anyhow::bail!(
                        "use_sliding_window=true for {class} requires explicit layer_types; export the resolved per-layer full_attention/sliding_attention schedule"
                    ),
                }
            }
        };
        let layers_without_rotary = if matches!(profile.rope_layers, RopeLayers::SlidingOnly)
            || (matches!(profile.windows, WindowPolicy::LocalRope) && configured_window.is_some())
        {
            widths
                .iter()
                .enumerate()
                .filter_map(|(i, width)| width.is_none().then_some(i))
                .collect()
        } else {
            no_rope
        };
        Ok(WindowSchedule {
            widths,
            layers_without_rotary,
        })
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
}
