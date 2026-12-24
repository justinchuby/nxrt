//! LFM3-VL's gated raster convolution and frame-local axial transformer.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        AxialRmsNorm, GatedVisionMlp, GridRotaryLayout,
        hybrid::{
            AxialGroupedAttention, AxialVisionHybrid, AxialVisionLayer, AxialVisionMixer,
            RasterProjector, SpatialGatedVisionConv,
        },
    },
    nn::{Activation, LayerNorm, Linear},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const FLOAT: DataType = DataType::Float32;
const ENTRY: &str = "import_lfm3_vision_checkpoint";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("lfm3_vl_vision").with_explicit_component(ENTRY);
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new("lfm3_vl").with_explicit_component(ENTRY);

pub struct ImportedLfm3Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: GridRotaryLayout,
    pub dtype: DataType,
}

/// One media item with dynamic frame count and merge-block-ordered Float32 patches.
/// `grid_thw` contains one row. Validate the patch matrix and attention budget
/// with `layout.validate_inputs`. A parent checkpoint also returns its projector's
/// language-space `pooler_output`; a standalone tower returns only patch features.
pub fn import_lfm3_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLfm3Vision> {
    ensure!(
        options.context_limit.is_none(),
        "LFM3 vision does not take a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity: Identity =
        serde_json::from_slice(&bytes).context("read LFM3 vision model_type")?;
    let (c, projector, parent_dtype) = match identity.model_type.as_str() {
        "lfm3_vl_vision" => (
            serde_json::from_slice(&bytes)
                .context("read original standalone Lfm3VlVisionModel config")?,
            None,
            None,
        ),
        "lfm3_vl" => {
            let p: Parent = serde_json::from_slice(&bytes)
                .context("read original LFM3-VL vision_config and projector geometry")?;
            let projector = p.projector()?;
            (
                p.vision_config,
                Some(projector),
                declared_dtype(p.dtype.as_deref(), p.torch_dtype.as_deref())?,
            )
        }
        model => anyhow::bail!(
            "LFM3 vision requires model_type=lfm3_vl or lfm3_vl_vision, got {model:?}; use an original vision or parent checkpoint"
        ),
    };
    let layout = c.validate()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(parent_dtype);
    let tower = c.bind(&source, layout, projector, dtype)?;
    let graph = tower.build(options.graph_limits).context(
        "build LFM3 vision packed frame-local axial attention and its gated raster depthwise layers",
    )?;
    let (component, weights) = bind_component(
        "lfm3_vl_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLfm3Vision {
        graph: component.into_parts().0,
        weights,
        layout: tower.layout,
        dtype: tower.dtype,
    })
}

#[derive(Deserialize)]
struct Identity {
    model_type: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyMap {
    #[serde(rename = "AutoConfig")]
    config: String,
    #[serde(rename = "AutoModel")]
    model: String,
    #[serde(rename = "AutoModelForImageTextToText")]
    generation: String,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: usize,
}

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Config,
    text_config: TextConfig,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<LegacyMap>,
    downsample_factor: Option<usize>,
    projector_hidden_size: Option<usize>,
    projector_hidden_act: Option<String>,
    projector_bias: Option<bool>,
    projector_layer_norm_eps: Option<f32>,
}

struct Projector {
    output: usize,
    hidden: usize,
    activation: Activation,
    bias: bool,
    epsilon: f32,
}

impl Parent {
    fn projector(&self) -> Result<Projector> {
        ensure!(self.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "Lfm3VlModel" || name == "Lfm3VlForConditionalGeneration")),
            "expected original LFM3-VL parent architecture, got {:?}", self.architectures);
        if let Some(map) = self.auto_map.as_ref() {
            ensure!(
                map.config == "configuration_lfm3_vl.Lfm3VlConfig"
                    && map.model == "modeling_lfm3_vl.Lfm3VlModel"
                    && map.generation == "modeling_lfm3_vl.Lfm3VlForConditionalGeneration",
                "LFM3-VL auto_map does not match the published metadata; supply the original data-only checkpoint"
            );
        }
        ensure!(
            self.downsample_factor
                .is_none_or(|f| f == self.vision_config.spatial_merge_size),
            "LFM3-VL downsample_factor {:?} must match vision spatial_merge_size={}; restore the original projector geometry",
            self.downsample_factor,
            self.vision_config.spatial_merge_size
        );
        let hidden = self.projector_hidden_size.unwrap_or(4096);
        let output = self.text_config.hidden_size;
        let epsilon = self.projector_layer_norm_eps.unwrap_or(1e-6);
        ensure!(
            [hidden, output]
                .into_iter()
                .all(|n| n > 0 && i64::try_from(n).is_ok())
                && epsilon.is_finite()
                && epsilon > 0.,
            "LFM3-VL projector needs positive Int64 widths and finite positive epsilon; got projector_hidden_size={hidden}, text hidden_size={output}, epsilon={epsilon}"
        );
        let activation = match self.projector_hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "silu" => Activation::Silu,
            other => anyhow::bail!(
                "unsupported LFM3-VL projector_hidden_act={other:?}; restore the original activation"
            ),
        };
        Ok(Projector {
            output,
            hidden,
            activation,
            bias: self.projector_bias.unwrap_or(true),
            epsilon,
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    hidden_size: usize,
    intermediate_size: usize,
    in_channels: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    rope_parameters: Option<Rope>,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    layer_types: Option<Vec<String>>,
    conv_kernel_size: usize,
    norm_eps: f32,
    output_hidden_states: bool,
    output_attentions: bool,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            dtype: None,
            torch_dtype: None,
            hidden_size: 1024,
            intermediate_size: 2560,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            rope_parameters: None,
            num_hidden_layers: 14,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: None,
            layer_types: None,
            conv_kernel_size: 3,
            norm_eps: 1e-5,
            output_hidden_states: false,
            output_attentions: false,
            _initializer_range: None,
            _transformers_version: None,
            _name_or_path: None,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<GridRotaryLayout> {
        ensure!(
            self.model_type == "lfm3_vl_vision"
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["Lfm3VlVisionModel"])
                && !self.output_hidden_states
                && !self.output_attentions,
            "LFM3 vision requires original standalone Lfm3VlVisionModel without auxiliary capture"
        );
        let valid = |d| d > 0 && i64::try_from(d).is_ok();
        let h = self.hidden_size;
        let q = self.num_attention_heads;
        let k = self.num_key_value_heads;
        ensure!(
            q > 0
                && k > 0
                && q.is_multiple_of(k)
                && h.is_multiple_of(q)
                && (h / q).is_multiple_of(4)
                && self.head_dim.is_none_or(|d| d == h / q)
                && h.checked_mul(3).is_some_and(valid)
                && valid(self.intermediate_size)
                && self.conv_kernel_size % 2 == 1
                && valid(self.conv_kernel_size)
                && (1..=512).contains(&self.num_hidden_layers)
                && self.norm_eps.is_finite()
                && self.norm_eps > 0.,
            "LFM3 vision requires head-divisible hidden size with axial width divisible by four, grouped K/V, and an odd positive convolution kernel"
        );
        ensure!(
            self.rope_parameters
                .as_ref()
                .and_then(|r| r.rope_type.as_deref())
                .is_none_or(|r| r == "axial")
                && self.theta() > 0.
                && self.theta().is_finite(),
            "LFM3 vision needs finite positive axial RoPE settings"
        );
        self.schedule()?;
        let patch_width = [
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|n| valid(*n))
        .context("LFM3 vision flattened patch dimensions must have positive Int64 product")?;
        ensure!(
            self.spatial_merge_size.checked_pow(2).is_some_and(valid),
            "LFM3 vision spatial_merge_size={} must be positive and its squared extent must fit Int64",
            self.spatial_merge_size
        );
        Ok(GridRotaryLayout {
            patch_width,
            hidden_width: h,
            output_width: h,
            heads: q,
            spatial_merge: self.spatial_merge_size,
        })
    }

    fn theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(1_000_000.)
    }

    fn schedule(&self) -> Result<Vec<&str>> {
        let schedule = self.layer_types.as_ref().map_or_else(
            || {
                (0..self.num_hidden_layers)
                    .map(|i| {
                        if i < 2 || i % 2 == 1 {
                            "conv"
                        } else {
                            "full_attention"
                        }
                    })
                    .collect()
            },
            |v| v.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        ensure!(
            schedule.len() == self.num_hidden_layers
                && schedule
                    .iter()
                    .all(|&x| matches!(x, "conv" | "full_attention")),
            "unsupported LFM3 vision layer_types={schedule:?}; provide one conv or full_attention per layer"
        );
        Ok(schedule)
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        mut layout: GridRotaryLayout,
        projector: Option<Projector>,
        dtype: Option<DataType>,
    ) -> Result<AxialVisionHybrid> {
        let namespaces: &[(&str, &str)] = if projector.is_some() {
            &[
                ("model.vision_tower.", "model.multi_modal_projector."),
                ("vision_tower.", "multi_modal_projector."),
            ]
        } else {
            &[("", "")]
        };
        let mut layouts = namespaces
            .iter()
            .copied()
            .flat_map(|(vision, proj)| {
                [("patch_embed", false), ("patchifier", true)]
                    .map(|(stem, legacy)| (vision, proj, stem, legacy))
            })
            .filter(|(vision, _, stem, _)| {
                let key = format!("{vision}{stem}.weight");
                source.tensors().any(|(name, _)| name == key)
            });
        let (Some((vision, proj, patch, legacy)), None) = (layouts.next(), layouts.next()) else {
            anyhow::bail!(
                "LFM3-VL needs exactly one original patch_embed.weight or patchifier.weight in the vision tower namespace"
            );
        };
        let path = |name| format!("{vision}{name}");
        let mut r = Roles::new(source, &format!("{vision}{patch}.weight"), dtype)?;
        r.source.retain(|name, _| {
            name.starts_with(vision) || (projector.is_some() && name.starts_with(proj))
        });
        ensure!(
            r.source.len() <= 16_384,
            "LFM3-VL exceeds the 16384-tensor vision admission limit; supply the original tower"
        );
        ensure!(
            matches!(r.dtype, FLOAT | DataType::BFloat16),
            "LFM3-VL needs original Float32 or BFloat16 vision tensors, got {:?}; do not retype checkpoint tensors",
            r.dtype
        );
        let (h, m) = (self.hidden_size, self.intermediate_size);
        let d = h / self.num_attention_heads;
        let k = d * self.num_key_value_heads;
        let patch = affine(&mut r, &path(patch), h, layout.patch_width, false)?;
        let norm = |r: &mut Roles<'_>, name: &str, width| -> Result<_> {
            Ok(AxialRmsNorm {
                weight: r.take_parameter(&format!("{name}.weight"), &[width])?,
                epsilon: self.norm_eps,
            })
        };
        let embedding_norm = norm(&mut r, &path("embedding_norm"), h)?;
        let mut layers = Vec::with_capacity(self.num_hidden_layers);
        for (i, kind) in self.schedule()?.into_iter().enumerate() {
            let key = |role| format!("{vision}layers.{i}.{role}");
            let mixer = if kind == "conv" {
                let c = self.conv_kernel_size;
                AxialVisionMixer::Conv(SpatialGatedVisionConv {
                    input: affine(&mut r, &key("conv.in_proj"), 3 * h, h, false)?,
                    weight: r.take_parameter(&key("conv.spatial_conv.weight"), &[h, 1, c, c])?,
                    output: affine(&mut r, &key("conv.out_proj"), h, h, false)?,
                })
            } else {
                AxialVisionMixer::Attention(Box::new(AxialGroupedAttention {
                    query: affine(&mut r, &key("self_attn.q_proj"), h, h, false)?,
                    key: affine(&mut r, &key("self_attn.k_proj"), k, h, false)?,
                    value: affine(&mut r, &key("self_attn.v_proj"), k, h, false)?,
                    query_norm: norm(
                        &mut r,
                        &key(if legacy {
                            "self_attn.q_layernorm"
                        } else {
                            "self_attn.q_norm"
                        }),
                        d,
                    )?,
                    key_norm: norm(
                        &mut r,
                        &key(if legacy {
                            "self_attn.k_layernorm"
                        } else {
                            "self_attn.k_norm"
                        }),
                        d,
                    )?,
                    output: affine(&mut r, &key("self_attn.out_proj"), h, h, false)?,
                }))
            };
            let ffn = GatedVisionMlp {
                gate: affine(&mut r, &key("feed_forward.w1"), m, h, false)?,
                up: affine(&mut r, &key("feed_forward.w3"), m, h, false)?,
                down: affine(&mut r, &key("feed_forward.w2"), h, m, false)?,
                activation: Activation::Silu,
                clamp: None,
            };
            layers.push(AxialVisionLayer {
                operator_norm: norm(&mut r, &key("operator_norm"), h)?,
                mixer,
                ffn_norm: norm(&mut r, &key("ffn_norm"), h)?,
                ffn,
            });
        }
        let projector = projector.map(|p| -> Result<_> {
            layout.output_width = p.output;
            let merged = h.checked_mul(self.spatial_merge_size)
                .and_then(|n| n.checked_mul(self.spatial_merge_size)).filter(|&n| i64::try_from(n).is_ok())
                .context("LFM3-VL merged projector input exceeds Int64; restore the original vision geometry")?;
            Ok(RasterProjector {
                norm: LayerNorm::new(
                    r.take_parameter(&format!("{proj}layer_norm.weight"),&[h])?,
                    Some(r.take_parameter(&format!("{proj}layer_norm.bias"),&[h])?),p.epsilon,FLOAT,
                )?,
                projection:affine(&mut r,&format!("{proj}linear_1"),p.hidden,merged,p.bias)?,
                output:affine(&mut r,&format!("{proj}linear_2"),p.output,p.hidden,p.bias)?,
                activation:p.activation,
            })
        }).transpose()?;
        ensure!(
            r.source.is_empty(),
            "unexpected LFM3-VL vision or projector tensor {:?}; restore the original weights",
            r.source.keys().next()
        );
        Ok(AxialVisionHybrid {
            layout,
            kv_heads: self.num_key_value_heads,
            theta: self.theta(),
            dtype: r.dtype,
            patch,
            norm: embedding_norm,
            layers,
            projector,
        })
    }
}

fn affine(r: &mut Roles<'_>, name: &str, out: usize, width: usize, bias: bool) -> Result<Linear> {
    let weight = r.take_parameter(&format!("{name}.weight"), &[out, width])?;
    let bias = bias
        .then(|| r.take_parameter(&format!("{name}.bias"), &[out]))
        .transpose()?;
    Ok(Linear::new(weight, bias, FLOAT)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_layers_always_use_convolution_in_default_schedule() {
        let c = Config {
            num_hidden_layers: 5,
            ..Config::default()
        };
        assert_eq!(
            c.schedule().unwrap(),
            ["conv", "conv", "full_attention", "conv", "full_attention"]
        );
    }
}
