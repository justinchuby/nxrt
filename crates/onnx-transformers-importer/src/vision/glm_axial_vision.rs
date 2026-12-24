//! GLM-5 Next packed axial vision.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    models::grid_rotary_vision::{
        AxialRmsNorm, GatedVisionMlp, GridRotaryLayout,
        downsample::{AxialDownsampleTower, AxialRmsBlock},
    },
    nn::{Activation, LayerNorm, Linear},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const FLOAT: DataType = DataType::Float32;
const ENTRY: &str = "import_glm5_next_vision_checkpoint";
pub(crate) const NEXT: FamilyRegistration =
    FamilyRegistration::new("glm5_next_vision").with_explicit_component(ENTRY);
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new("glm5_next").with_explicit_component(ENTRY);

pub struct ImportedGlm5NextVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: GridRotaryLayout,
    pub dtype: DataType,
}

/// Import the original standalone or parent GLM-5 Next axial tower. The `hidden_states` input is
/// flattened Float32 pixels in channel, time, height, width order, with
/// block-major patch rows. Validate `grid_thw` against `layout` before running.
/// The two outputs are the downsampled and merged rows in checkpoint dtype.
pub fn import_glm5_next_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedGlm5NextVision> {
    ensure!(
        options.context_limit.is_none(),
        "GLM-5 Next vision does not accept a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let (c, parent, parent_dtype) = match identity.model_type.as_str() {
        "glm5_next_vision" => (
            serde_json::from_slice(&bytes)
                .context("read original standalone GLM-5 Next vision config")?,
            false,
            None,
        ),
        "glm5_next" => {
            let p: Parent = serde_json::from_slice(&bytes)
                .context("read original GLM-5 Next parent vision_config")?;
            ensure!(p.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "Glm5NextForConditionalGeneration" || name == "Glm5NextModel")),
                "unsupported GLM-5 Next parent architectures {:?}; supply an original multimodal checkpoint", p.architectures);
            (
                p.vision_config,
                true,
                declared_dtype(p.dtype.as_deref(), p.torch_dtype.as_deref())?,
            )
        }
        other => anyhow::bail!(
            "GLM-5 Next vision requires model_type=glm5_next or glm5_next_vision, got {other:?}; supply the original config"
        ),
    };
    c.validate()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(parent_dtype);
    let tower = c.bind(&source, parent, dtype)?;
    let graph = tower.build(options.graph_limits).context(
        "build portable packed GLM axial vision with Q/K RMS, spatial downsampling and the original gated merger",
    )?;
    let (artifact, weights) = bind_component(
        "glm5_next_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedGlm5NextVision {
        graph: artifact.into_parts().0,
        weights,
        layout: tower.layout,
        dtype: tower.dtype,
    })
}

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Config,
    dtype: Option<String>,
    torch_dtype: Option<String>,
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
    #[serde(alias = "num_hidden_layers")]
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    out_hidden_size: usize,
    hidden_act: String,
    attention_bias: bool,
    attention_dropout: f32,
    #[serde(alias = "num_attention_heads")]
    num_heads: usize,
    head_dim: Option<usize>,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    rms_norm_eps: f32,
    rope_parameters: Option<Rope>,
    rope_theta: Option<f32>,
    projection_intermediate_size: Option<usize>,
    swiglu_limit: Option<f32>,
    output_hidden_states: bool,
    output_attentions: bool,
    #[serde(rename = "image_size")]
    _image_size: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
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
            depth: 24,
            hidden_size: 1024,
            intermediate_size: 4096,
            out_hidden_size: 1536,
            hidden_act: "silu".into(),
            attention_bias: true,
            attention_dropout: 0.,
            num_heads: 16,
            head_dim: None,
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            rms_norm_eps: 1e-5,
            rope_parameters: None,
            rope_theta: None,
            projection_intermediate_size: None,
            swiglu_limit: None,
            output_hidden_states: false,
            output_attentions: false,
            _image_size: None,
            _initializer_range: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

struct Geometry {
    layout: GridRotaryLayout,
    head: usize,
    qkv: usize,
    context: usize,
    clamp: f32,
    theta: f32,
    activation: Activation,
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == "glm5_next_vision"
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["Glm5NextVisionModel"])
                && !self.output_hidden_states
                && !self.output_attentions,
            "expected original glm5_next_vision / Glm5NextVisionModel without auxiliary captures; got model_type={:?}, architectures={:?}",
            self.model_type,
            self.architectures
        );
        Ok(())
    }

    fn geometry(&self) -> Result<Geometry> {
        let h = self.hidden_size;
        let heads = self.num_heads;
        let merge = self.spatial_merge_size;
        let d = self.out_hidden_size;
        let checked = |parts: &[usize]| {
            parts
                .iter()
                .try_fold(1usize, |v, &n| v.checked_mul(n))
                .filter(|&n| n > 0 && i64::try_from(n).is_ok())
                .with_context(|| {
                    format!("GLM axial dimensions {parts:?} must have a positive Int64 product")
                })
        };
        ensure!(
            heads > 0
                && h > 0
                && h.is_multiple_of(heads)
                && (h / heads).is_multiple_of(4)
                && self.head_dim.is_none_or(|width| width == h / heads)
                && (1..=512).contains(&self.depth),
            "invalid GLM axial hidden_size={h}, num_heads={heads}, head_dim={:?}, depth={}; each original head width must be divisible by four",
            self.head_dim,
            self.depth
        );
        checked(&[merge, merge])?;
        checked(&[self.intermediate_size])?;
        let patch_width = checked(&[
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ])?;
        let qkv = checked(&[h, 3])?;
        let clamp = self.swiglu_limit.unwrap_or(10.);
        ensure!(
            clamp.is_finite() && clamp > 0.,
            "unsupported GLM-5 Next swiglu_limit={clamp}; supply the original positive clamp"
        );
        let context = checked(&[self.projection_intermediate_size.unwrap_or(10240)])?;
        checked(&[d])?;
        let r = self.rope_parameters.as_ref();
        ensure!(
            r.and_then(|r| r.rope_type.as_deref())
                .is_none_or(|name| name == "axial")
                && r.and_then(|r| r.rope_theta)
                    .zip(self.rope_theta)
                    .is_none_or(|(a, b)| a == b),
            "GLM vision requires one consistent axial RoPE declaration"
        );
        let theta = r
            .and_then(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(10000.);
        ensure!(
            theta.is_finite()
                && theta > 0.
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && (0. ..=1.).contains(&self.attention_dropout),
            "invalid GLM axial theta={theta}, rms_norm_eps={}, attention_dropout={}; restore positive epsilon, positive theta and valid dropout",
            self.rms_norm_eps,
            self.attention_dropout
        );
        let activation = match self.hidden_act.as_str() {
            "silu" => Activation::Silu,
            "gelu" => Activation::GeluErf,
            "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
            v => anyhow::bail!(
                "GLM axial vision hidden_act={v:?} is unsupported; supply original SiLU or GELU gates"
            ),
        };
        Ok(Geometry {
            layout: GridRotaryLayout {
                patch_width,
                hidden_width: h,
                output_width: d,
                heads,
                spatial_merge: merge,
            },
            head: h / heads,
            qkv,
            context,
            clamp,
            theta,
            activation,
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        parent: bool,
        dtype: Option<DataType>,
    ) -> Result<AxialDownsampleTower> {
        const PATCH: &str = "patch_embed.proj.weight";
        let prefix = if parent {
            let mut candidates = ["model.visual.", "visual."].into_iter().filter(|prefix| {
                let name = format!("{prefix}{PATCH}");
                source.tensors().any(|(key, _)| key == name)
            });
            let (Some(prefix), None) = (candidates.next(), candidates.next()) else {
                anyhow::bail!(
                    "GLM-5 Next needs exactly one original model.visual.{PATCH} or visual.{PATCH}; restore an unambiguous tower"
                );
            };
            prefix
        } else {
            ""
        };
        let role = |name| format!("{prefix}{name}");
        let g = self.geometry()?;
        let mut roles = Roles::new(source, &role(PATCH), dtype)?;
        roles.source.retain(|name, _| name.starts_with(prefix));
        ensure!(
            roles.source.len() <= 16_384,
            "GLM-5 Next vision exceeds the 16384-tensor admission limit; supply the original tower"
        );
        let dtype = roles.dtype;
        let (h, d, k, p) = (
            self.hidden_size,
            self.out_hidden_size,
            self.spatial_merge_size,
            self.patch_size,
        );
        let patch = roles.take(
            &role(PATCH),
            &[h, self.in_channels, self.temporal_patch_size, p, p],
        )?;
        let mut patch = roles
            .bindings
            .remove(&patch)
            .context("internal GLM axial patch binding disappeared")?;
        patch.logical_shape = vec![h, g.layout.patch_width];
        let patch_projection = Linear::new(
            Parameter::new(patch),
            Some(roles.take_parameter(&role("patch_embed.proj.bias"), &[h])?),
            FLOAT,
        )?;
        let mut blocks = Vec::with_capacity(self.depth);
        for i in 0..self.depth {
            let key = |name| format!("{prefix}blocks.{i}.{name}");
            blocks.push(AxialRmsBlock {
                attention_norm: self.rms(&mut roles, &key("norm1"), h)?,
                qkv: affine(&mut roles, &key("attn.qkv"), g.qkv, h, self.attention_bias)?,
                query_norm: self.rms(&mut roles, &key("attn.q_norm"), g.head)?,
                key_norm: self.rms(&mut roles, &key("attn.k_norm"), g.head)?,
                attention_output: affine(&mut roles, &key("attn.proj"), h, h, self.attention_bias)?,
                mlp_norm: self.rms(&mut roles, &key("norm2"), h)?,
                mlp: Self::gated(
                    &mut roles,
                    &key("mlp"),
                    h,
                    self.intermediate_size,
                    self.attention_bias,
                    &g,
                )?,
            });
        }
        let trunk_norm = self.rms(&mut roles, &role("post_layernorm"), h)?;
        let downsample_weight = roles.take_parameter(&role("downsample.weight"), &[d, h, k, k])?;
        let downsample_bias = roles.take_parameter(&role("downsample.bias"), &[d])?;
        let merger_projection = affine(&mut roles, &role("merger.proj"), d, d, false)?;
        let merger_norm = LayerNorm::new(
            roles.take_parameter(&role("merger.post_projection_norm.weight"), &[d])?,
            Some(roles.take_parameter(&role("merger.post_projection_norm.bias"), &[d])?),
            1e-5,
            FLOAT,
        )?;
        let merger_mlp = Self::gated(&mut roles, &role("merger"), d, g.context, false, &g)?;
        ensure!(
            roles.source.is_empty(),
            "unexpected GLM-5 Next vision tensor {:?}; use the original vision tower weights",
            roles.source.keys().next()
        );
        Ok(AxialDownsampleTower {
            layout: g.layout,
            theta: g.theta,
            dtype,
            patch_projection,
            blocks,
            trunk_norm,
            downsample_weight,
            downsample_bias,
            merger_projection,
            merger_norm,
            merger_mlp,
        })
    }

    fn rms(&self, roles: &mut Roles<'_>, name: &str, width: usize) -> Result<AxialRmsNorm> {
        Ok(AxialRmsNorm {
            weight: roles.take_parameter(&format!("{name}.weight"), &[width])?,
            epsilon: self.rms_norm_eps,
        })
    }

    fn gated(
        roles: &mut Roles<'_>,
        name: &str,
        h: usize,
        inner: usize,
        bias: bool,
        g: &Geometry,
    ) -> Result<GatedVisionMlp> {
        Ok(GatedVisionMlp {
            gate: affine(roles, &format!("{name}.gate_proj"), inner, h, bias)?,
            up: affine(roles, &format!("{name}.up_proj"), inner, h, bias)?,
            down: affine(roles, &format!("{name}.down_proj"), h, inner, bias)?,
            activation: g.activation,
            clamp: Some(g.clamp),
        })
    }
}

fn affine(
    roles: &mut Roles<'_>,
    name: &str,
    out: usize,
    width: usize,
    bias: bool,
) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{name}.weight"), &[out, width])?,
        bias.then(|| roles.take_parameter(&format!("{name}.bias"), &[out]))
            .transpose()?,
        FLOAT,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonpositive_swiglu_clamps() {
        let cfg = Config {
            swiglu_limit: Some(0.),
            ..Default::default()
        };
        let Err(err) = cfg.geometry() else {
            panic!("zero clamp unexpectedly admitted")
        };
        assert!(err.to_string().contains("swiglu_limit=0"));
    }
}
