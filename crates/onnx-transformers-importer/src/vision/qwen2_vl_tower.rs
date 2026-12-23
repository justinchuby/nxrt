//! Qwen2-VL visual tower only, following Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::grid_rotary_vision::{
        GridRotaryActivation, GridRotaryBlock, GridRotaryLayout, GridRotaryMerger, GridRotaryNorm,
        GridRotaryVision,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Envelope {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Option<Config>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    depth: Option<usize>,
    num_hidden_layers: Option<usize>,
    embed_dim: Option<usize>,
    hidden_size: Option<usize>,
    hidden_act: Option<String>,
    mlp_ratio: Option<usize>,
    num_heads: Option<usize>,
    num_attention_heads: Option<usize>,
    head_dim: Option<usize>,
    in_channels: Option<usize>,
    in_chans: Option<usize>,
    patch_size: Option<usize>,
    spatial_patch_size: Option<usize>,
    temporal_patch_size: Option<usize>,
    spatial_merge_size: Option<usize>,
    rope_parameters: Option<AxialRope>,
    rope_scaling: Option<AxialRope>,
    rope_theta: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_attn_implementation")]
    attention_implementation: Option<String>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_commit_hash")]
    _commit_hash: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AxialRope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

struct Geometry {
    layout: GridRotaryLayout,
    channels: usize,
    temporal_patch: usize,
    spatial_patch: usize,
    merged_width: usize,
    intermediate_width: usize,
    qkv_width: usize,
    layers: usize,
    theta: f32,
    activation: GridRotaryActivation,
    dtype: Option<DataType>,
    standalone: bool,
}

fn resolve_pair(
    field: &str,
    primary: Option<usize>,
    alias: Option<usize>,
    default: usize,
) -> Result<usize> {
    ensure!(
        primary.zip(alias).is_none_or(|(a, b)| a == b),
        "Qwen2-VL vision {field} has conflicting values {primary:?} and {alias:?}; restore the original config"
    );
    Ok(primary.or(alias).unwrap_or(default))
}

fn product(field: &str, dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| {
            format!(
                "Qwen2-VL vision {field} dimensions {dims:?} must have a positive Int64 product"
            )
        })
}

impl Geometry {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let env: Envelope = serde_json::from_slice(bytes)
            .context("read Qwen2-VL config.json; supply the original data-only config")?;
        ensure!(
            env.auto_map.is_none(),
            "Qwen2-VL vision does not admit custom auto_map code; supply the built-in visual tower config"
        );
        let standalone = env.model_type == "qwen2_vl_vision";
        let (c, root_dtype) = if standalone {
            ensure!(
                env.vision_config.is_none(),
                "Qwen2-VL standalone vision config must declare its visual geometry directly"
            );
            (
                serde_json::from_slice(bytes).context("read standalone Qwen2-VL vision config")?,
                None,
            )
        } else {
            ensure!(
                env.model_type == "qwen2_vl"
                    && env.architectures.as_deref().is_none_or(|names| matches!(
                        names,
                        [name] if name == "Qwen2VLForConditionalGeneration" || name == "Qwen2VLModel"
                    )),
                "expected Qwen2-VL model_type/architectures, got {:?}/{:?}; select the original vision tower or its parent checkpoint",
                env.model_type,
                env.architectures
            );
            (
                env.vision_config.context("Qwen2-VL parent config has no vision_config; restore the checkpoint's visual declaration")?,
                declared_dtype(env.dtype.as_deref(), env.torch_dtype.as_deref())?,
            )
        };
        ensure!(
            c.model_type
                .as_deref()
                .is_none_or(|s| matches!(s, "qwen2_vl_vision" | "qwen2_vl"))
                && c.architectures.as_deref().is_none_or(|names| matches!(
                    names,
                    [name] if name == "Qwen2VisionTransformerPretrainedModel"
                )),
            "unexpected Qwen2-VL vision model_type/architectures {:?}/{:?}; use the original visual transformer",
            c.model_type,
            c.architectures
        );
        ensure!(
            c.attention_implementation
                .as_deref()
                .is_none_or(|name| matches!(name, "eager" | "sdpa")),
            "unsupported Qwen2-VL vision _attn_implementation={:?}; use the original frame-local eager or SDPA visual attention",
            c.attention_implementation
        );
        let hidden = c.embed_dim.unwrap_or(1280);
        let output = c.hidden_size.unwrap_or(3584);
        let heads = resolve_pair("num_heads", c.num_heads, c.num_attention_heads, 16)?;
        let layers = resolve_pair("depth", c.depth, c.num_hidden_layers, 32)?;
        ensure!(
            heads > 0
                && hidden.is_multiple_of(heads)
                && hidden / heads > 0
                && (hidden / heads).is_multiple_of(4)
                && c.head_dim.is_none_or(|d| d == 0 || d == hidden / heads),
            "Qwen2-VL vision embed_dim={hidden}, num_heads={heads} and head_dim={:?} must describe equal attention heads with positive width divisible by four",
            c.head_dim
        );
        ensure!(
            (1..=512).contains(&layers),
            "Qwen2-VL vision depth={layers} must be in 1..=512; restore the original block count"
        );
        let channels = c.in_channels.unwrap_or(3);
        let spatial_patch = c.patch_size.unwrap_or(14);
        let temporal_patch = c.temporal_patch_size.unwrap_or(2);
        let spatial_merge = c.spatial_merge_size.unwrap_or(2);
        ensure!(
            c.in_chans.is_none_or(|n| n == channels)
                && c.spatial_patch_size.is_none_or(|n| n == spatial_patch),
            "Qwen2-VL vision legacy in_chans={:?} or spatial_patch_size={:?} disagrees with effective in_channels={channels} or patch_size={spatial_patch}; restore the original patch geometry",
            c.in_chans,
            c.spatial_patch_size
        );
        let patch_width = product(
            "flattened_patch_width",
            &[channels, temporal_patch, spatial_patch, spatial_patch],
        )?;
        product("hidden_size", &[output])?;
        let merged_width = product("merger width", &[hidden, spatial_merge, spatial_merge])?;
        let qkv_width = product("qkv width", &[hidden, 3])?;
        let intermediate_width = product("MLP width", &[hidden, c.mlp_ratio.unwrap_or(4)])?;
        let activation = match c.hidden_act.as_deref().unwrap_or("quick_gelu") {
            "quick_gelu" => GridRotaryActivation::QuickGelu,
            "gelu" => GridRotaryActivation::Standard(Activation::GeluErf),
            name => anyhow::bail!(
                "unsupported Qwen2-VL vision hidden_act={name:?}; this route admits original quick_gelu or gelu checkpoints only"
            ),
        };
        ensure!(
            c.rope_parameters.is_none() || c.rope_scaling.is_none(),
            "Qwen2-VL vision has both rope_parameters and legacy rope_scaling; supply one original axial RoPE declaration"
        );
        let rope = c.rope_parameters.or(c.rope_scaling);
        ensure!(
            rope.as_ref()
                .and_then(|r| r.rope_type.as_deref())
                .is_none_or(|name| matches!(name, "default" | "axial")),
            "Qwen2-VL vision requires axial 2D RoPE; text mRoPE and scaling variants are not visual configurations"
        );
        let nested_theta = rope.and_then(|r| r.rope_theta);
        ensure!(
            nested_theta.zip(c.rope_theta).is_none_or(|(a, b)| a == b),
            "Qwen2-VL vision rope_theta has conflicting nested and legacy values; supply the original visual frequency base"
        );
        let theta = nested_theta.or(c.rope_theta).unwrap_or(10_000.0);
        ensure!(
            theta.is_finite() && theta > 0.0,
            "Qwen2-VL vision rope_theta={theta} must be finite and positive"
        );
        Ok(Self {
            layout: GridRotaryLayout {
                patch_width,
                hidden_width: hidden,
                output_width: output,
                heads,
                spatial_merge,
            },
            channels,
            temporal_patch,
            spatial_patch,
            merged_width,
            intermediate_width,
            qkv_width,
            layers,
            theta,
            activation,
            dtype: declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(root_dtype),
            standalone,
        })
    }

    fn bind(self, source: &AdmittedSafeTensors) -> Result<GridRotaryVision> {
        const PATCH_PROJ: &str = "patch_embed.proj.weight";
        ensure!(
            source.tensors().count() <= 16_384,
            "Qwen2-VL checkpoint exceeds the 16384-tensor admission limit"
        );
        let roots: &[&str] = if self.standalone {
            &[""]
        } else {
            &["visual.", "model.visual."]
        };
        let mut found = roots.iter().copied().filter(|root| {
            let key = format!("{root}{PATCH_PROJ}");
            source.tensors().any(|(name, _)| name == key)
        });
        let root = found.next().with_context(|| {
            format!("Qwen2-VL is missing {PATCH_PROJ:?} in {roots:?}; supply the original visual weights matching this config")
        })?;
        ensure!(
            found.next().is_none(),
            "Qwen2-VL has multiple visual weight namespaces; supply a single original visual tower"
        );
        let patch_key = format!("{root}{PATCH_PROJ}");
        let mut roles = Roles::new(source, &patch_key, self.dtype)?;
        let hidden = self.layout.hidden_width;
        let patch_weight = roles.take(
            &patch_key,
            &[
                hidden,
                self.channels,
                self.temporal_patch,
                self.spatial_patch,
                self.spatial_patch,
            ],
        )?;
        // A nonoverlapping Conv3d over each already flattened channel/time/height/width patch
        // is exactly an output-row projection; keep the rank-five external initializer.
        roles
            .bindings
            .get_mut(&patch_weight)
            .context("internal Qwen2-VL patch binding missing after admission")?
            .logical_shape = vec![hidden, self.layout.patch_width];
        let mut blocks = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let stem = format!("{root}blocks.{i}");
            blocks.push(GridRotaryBlock {
                attention_norm: norm(&mut roles, &format!("{stem}.norm1"), hidden)?,
                qkv: linear(
                    &mut roles,
                    &format!("{stem}.attn.qkv"),
                    hidden,
                    self.qkv_width,
                )?,
                attention_out: linear(&mut roles, &format!("{stem}.attn.proj"), hidden, hidden)?,
                mlp_norm: norm(&mut roles, &format!("{stem}.norm2"), hidden)?,
                mlp_in: linear(
                    &mut roles,
                    &format!("{stem}.mlp.fc1"),
                    hidden,
                    self.intermediate_width,
                )?,
                mlp_out: linear(
                    &mut roles,
                    &format!("{stem}.mlp.fc2"),
                    self.intermediate_width,
                    hidden,
                )?,
            });
        }
        let merger = GridRotaryMerger {
            norm: norm(&mut roles, &format!("{root}merger.ln_q"), hidden)?,
            mlp_in: linear(
                &mut roles,
                &format!("{root}merger.mlp.0"),
                self.merged_width,
                self.merged_width,
            )?,
            mlp_out: linear(
                &mut roles,
                &format!("{root}merger.mlp.2"),
                self.merged_width,
                self.layout.output_width,
            )?,
        };
        if let Some(key) = roles
            .source
            .keys()
            .find(|key| roots.iter().any(|root| key.starts_with(*root)))
        {
            anyhow::bail!(
                "unexpected Qwen2-VL visual tensor {key:?}; restore the original matching vision config and weights"
            );
        }
        Ok(GridRotaryVision {
            layout: self.layout,
            patch_weight,
            block_activation: self.activation,
            norm_epsilon: 1e-6,
            rotary_theta: self.theta,
            dtype: roles.dtype,
            blocks,
            merger,
            tensors: roles.bindings,
        })
    }
}

fn norm(roles: &mut Roles<'_>, stem: &str, hidden: usize) -> Result<GridRotaryNorm> {
    Ok(GridRotaryNorm {
        weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
        bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
    })
}

fn linear(roles: &mut Roles<'_>, stem: &str, input: usize, output: usize) -> Result<LinearWeights> {
    Ok(LinearWeights {
        weight: roles.take(&format!("{stem}.weight"), &[output, input])?,
        bias: Some(roles.take(&format!("{stem}.bias"), &[output])?),
        scale: None,
    })
}

pub(crate) type PreparedQwen2VlTower =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<GridRotaryVision>>;

pub(crate) fn prepare_qwen2_vl_tower(bytes: &[u8]) -> Result<PreparedQwen2VlTower> {
    let geometry = Geometry::parse(bytes)?;
    Ok(Box::new(move |source| geometry.bind(source)))
}

/// Packed Qwen2-VL visual features, without an image processor or language model.
pub struct ImportedQwen2VlTower {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: GridRotaryLayout,
    pub output_dtype: DataType,
}

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("qwen2_vl")
        .with_explicit_component("import_qwen2_vl_tower_checkpoint");

/// Import the local Qwen2-VL visual tower in evaluation mode.
///
/// Inputs are Float32 `flattened_patches` `[patches, patch_width]` in processor
/// merge-block order with each row flattened as `[channel, time, height, width]`,
/// and Int64 `grid_thw` `[media_items, 3]` in temporal/spatial patch units.
/// Call `layout.validate_inputs` before dispatch with the caller's attention budget.
/// Outputs in visual checkpoint dtype are `last_hidden_state` `[patches, embed_dim]`
/// and `pooler_output` `[merged_patches, vision_hidden_size]`; both are packed.
pub fn import_qwen2_vl_tower_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQwen2VlTower> {
    ensure!(
        options.context_limit.is_none(),
        "Qwen2-VL visual tower does not take a text context_limit; omit that option"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let prepare = prepare_qwen2_vl_tower(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let model = prepare(&source)?;
    let graph = model
        .build(options.graph_limits)
        .context("build the Qwen2-VL visual tower")?;
    let (graph, weights) = bind_component(
        "qwen2_vl_visual",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedQwen2VlTower {
        graph: graph.into_parts().0,
        weights,
        layout: model.layout,
        output_dtype: model.dtype,
    })
}
