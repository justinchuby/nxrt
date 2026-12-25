//! Packed Muse Spark and Glimmer vision encoders.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver, vision::layer_norm,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        axial_patch_encoder::{AxialPatchBlock, AxialPatchEncoder},
        clip::AttentionWeights,
        patch_token_encoder::{Attention, Block},
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const ENTRY: &str = "import_muse_vision_checkpoint";
pub(crate) const GLIMMER: FamilyRegistration =
    FamilyRegistration::new("muse_glimmer_vision").with_explicit_component(ENTRY);
pub(crate) const SPARK: FamilyRegistration =
    FamilyRegistration::new("muse_spark_vision").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    head_dim: Option<usize>,
    patch_size: Option<usize>,
    patch_temporal: Option<usize>,
    merge_size: Option<usize>,
    pos_emb_height: Option<usize>,
    pos_emb_width: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    layer_types: Option<Vec<Layer>>,
    rope_parameters: Option<Rope>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Layer {
    FullAttention,
    WindowAttention,
}

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Config,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

/// Packed raster layout expected by the imported graph.
#[derive(Clone, Copy)]
pub struct MuseVisionLayout {
    pub patch_width: usize,
    pub output_width: usize,
    heads: usize,
    side: usize,
    merge: NonZeroUsize,
    windowed: bool,
}

/// Flat graph inputs for positions `[patches, 2]`, interpolation `[patches, 4]`,
/// and the frame, optional window, and shuffle vectors `[patches]`.
pub struct MuseVisionPlan {
    pub position_ids: Vec<i64>,
    pub frame_ids: Vec<i64>,
    pub window_ids: Option<Vec<i64>>,
    pub interp_indices: Vec<i64>,
    pub interp_weights: Vec<f32>,
    pub shuffle_indices: Vec<i64>,
}

fn product(role: &str, dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| format!("Muse vision {role} dimensions {dims:?} need a positive Int64 product; restore the original geometry"))
}

impl MuseVisionLayout {
    /// Prepare layout inputs for frame-major raster patches and reject requests
    /// whose dense attention score tensor would exceed `attention_budget`.
    pub fn plan(
        self,
        patch_shape: [usize; 2],
        grids: &[[usize; 3]],
        attention_budget: usize,
    ) -> Result<MuseVisionPlan> {
        let [rows, width] = patch_shape;
        let merge = self.merge.get();
        ensure!(
            width == self.patch_width && !grids.is_empty(),
            "Muse vision needs nonempty grid_thw and pixel_values width {}, got {patch_shape:?}",
            self.patch_width
        );
        let mut total = 0usize;
        for (i, &[t, h, w]) in grids.iter().enumerate() {
            ensure!(
                h.is_multiple_of(merge) && w.is_multiple_of(merge),
                "Muse grid {i} {h}x{w} must divide into {merge}x{merge} patch groups"
            );
            total = total
                .checked_add(product("media grid", &[t, h, w])?)
                .filter(|&n| n <= rows)
                .context("Muse grid_thw requires more patches than pixel_values")?;
        }
        ensure!(
            total == rows,
            "Muse grid_thw describes {total} patches but pixel_values contains {rows}"
        );
        let scores = product("attention-score elements", &[rows, rows, self.heads])?;
        ensure!(
            scores <= attention_budget,
            "Muse vision needs {scores} attention-score elements, exceeding budget {attention_budget}; split the media batch"
        );
        let interpolation = product("interpolation entries", &[rows, 4])?;
        let mut plan = MuseVisionPlan {
            position_ids: Vec::with_capacity(rows * 2),
            frame_ids: Vec::with_capacity(rows),
            window_ids: self.windowed.then(|| Vec::with_capacity(rows)),
            interp_indices: Vec::with_capacity(interpolation),
            interp_weights: Vec::with_capacity(interpolation),
            shuffle_indices: Vec::with_capacity(rows),
        };
        let taps = |i: usize, extent: usize| {
            let x = (i as f32 + 0.5) * self.side as f32 / extent as f32 - 0.5;
            let start = x.floor() as i64;
            let frac = x - x.floor();
            [(start, 1. - frac), (start + 1, frac)].map(|(p, w)| {
                if (0..self.side as i64).contains(&p) {
                    (p as usize, w)
                } else {
                    (0, 0.)
                }
            })
        };
        let (mut offset, mut frame) = (0usize, 0i64);
        for &[t, h, w] in grids {
            for _ in 0..t {
                for i in 0..h * w {
                    let (r, c) = (i / w, i % w);
                    plan.position_ids.extend([c as i64 + 1, r as i64 + 1]);
                    plan.frame_ids.push(frame);
                    if let Some(ids) = &mut plan.window_ids {
                        ids.push((r / self.side * w.div_ceil(self.side) + c / self.side) as i64);
                    }
                    // Muse samples the table using a width-major interpolation grid.
                    for (r, wy) in taps(i / h, w) {
                        for (c, wx) in taps(i % h, h) {
                            plan.interp_indices.push((r * self.side + c) as i64);
                            plan.interp_weights.push(wy * wx);
                        }
                    }
                }
                for r in (0..h).step_by(merge) {
                    for c in (0..w).step_by(merge) {
                        for dy in 0..merge {
                            for dx in 0..merge {
                                plan.shuffle_indices
                                    .push((offset + (r + dy) * w + c + dx) as i64);
                            }
                        }
                    }
                }
                offset += h * w;
                frame += 1;
            }
        }
        Ok(plan)
    }
}

pub struct ImportedMuseVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: MuseVisionLayout,
    pub dtype: DataType,
}

/// Import an original standalone or parent Muse vision encoder. Feed Float32
/// raster `pixel_values` and the outputs of `layout.plan`. `last_hidden_state`
/// holds merged rows in checkpoint dtype, ready for the Muse projector.
pub fn import_muse_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMuseVision> {
    ensure!(
        options.context_limit.is_none(),
        "Muse vision has no text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?.model_type;
    let (key, class, parent) = match identity.as_str() {
        "muse_glimmer" => ("muse_glimmer_vision", "MuseGlimmer", true),
        "muse_spark" => ("muse_spark_vision", "MuseSpark", true),
        "muse_glimmer_vision" => ("muse_glimmer_vision", "MuseGlimmer", false),
        "muse_spark_vision" => ("muse_spark_vision", "MuseSpark", false),
        other => anyhow::bail!(
            "Muse vision does not recognize model_type={other:?}; supply an original Muse vision or parent config"
        ),
    };
    let (c, parent_dtype) = if parent {
        let p: Parent =
            serde_json::from_slice(&bytes).context("read original Muse parent vision_config")?;
        ensure!(p.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == &format!("{class}Model") || name == &format!("{class}ForConditionalGeneration"))),
            "unexpected Muse parent architectures {:?}; use the original {class} checkpoint", p.architectures);
        (
            p.vision_config,
            declared_dtype(p.dtype.as_deref(), p.torch_dtype.as_deref())?,
        )
    } else {
        (
            serde_json::from_slice(&bytes)
                .context("read original standalone Muse vision config")?,
            None,
        )
    };
    ensure!(
        c.model_type == key
            && c.architectures
                .as_deref()
                .is_none_or(|a| matches!(a, [name] if name == &format!("{class}VisionModel")))
            && c.output_hidden_states != Some(true)
            && c.output_attentions != Some(true),
        "Muse vision requires the original {class}VisionModel without optional capture; got {:?} {:?}",
        c.model_type,
        c.architectures
    );
    let h = c.hidden_size.unwrap_or(1536);
    let inner = c.intermediate_size.unwrap_or(8960);
    let heads = c.num_attention_heads.unwrap_or(16);
    let depth = c.num_hidden_layers.unwrap_or(50);
    ensure!(
        heads > 0
            && h >= heads
            && h.is_multiple_of(heads)
            && (h / heads).is_multiple_of(4)
            && c.head_dim.is_none_or(|d| d == h / heads)
            && (1..=512).contains(&depth),
        "Muse vision hidden_size={h}, heads={heads}, depth={depth} must describe axial heads divisible by four and 1..=512 layers"
    );
    product("intermediate size", &[inner])?;
    let edge = c.patch_size.unwrap_or(14);
    let patch_width = product(
        "patch width",
        &[3, c.patch_temporal.unwrap_or(2), edge, edge],
    )?;
    let merge = NonZeroUsize::new(c.merge_size.unwrap_or(2))
        .context("Muse vision merge_size must be positive")?;
    let output_width = product("merged output width", &[h, merge.get(), merge.get()])?;
    let side = c.pos_emb_height.unwrap_or(32);
    ensure!(
        side == c.pos_emb_width.unwrap_or(32),
        "Muse vision requires a square position table; restore matching position height and width"
    );
    let table = product("position table", &[side, side])?;
    let epsilon = c.layer_norm_eps.unwrap_or(1e-5);
    let theta = c
        .rope_parameters
        .as_ref()
        .and_then(|r| r.rope_theta)
        .unwrap_or(10000.);
    ensure!(
        c.rope_parameters
            .as_ref()
            .and_then(|r| r.rope_type.as_deref())
            .is_none_or(|r| r == "axial")
            && theta.is_finite()
            && theta > 0.
            && epsilon.is_finite()
            && epsilon > 0.,
        "Muse vision requires axial RoPE with finite positive theta and normalization epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" => Activation::Silu,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "unsupported Muse vision activation {other:?}; supply a supported source config"
        ),
    };
    let layers = c.layer_types.unwrap_or_else(|| {
        (1..=depth)
            .map(|i| {
                if i == depth || i.is_multiple_of(4) {
                    Layer::FullAttention
                } else {
                    Layer::WindowAttention
                }
            })
            .collect()
    });
    ensure!(
        layers.len() == depth,
        "Muse vision layer_types must have {depth} entries, got {}",
        layers.len()
    );
    let windowed = layers.contains(&Layer::WindowAttention);
    let layout = MuseVisionLayout {
        patch_width,
        output_width,
        heads,
        side,
        merge,
        windowed,
    };
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let anchor = "patch_embedder.patch_embedding.weight";
    let prefix = if parent {
        let mut choices = ["model.vision_tower.", "vision_tower."]
            .into_iter()
            .filter(|p| {
                let name = format!("{p}{anchor}");
                source.tensors().any(|(key, _)| key == name)
            });
        let (Some(prefix), None) = (choices.next(), choices.next()) else {
            anyhow::bail!("Muse parent needs exactly one original vision_tower.{anchor} namespace");
        };
        prefix
    } else {
        ""
    };
    let name = |role| format!("{prefix}{role}");
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(parent_dtype);
    let mut r = Roles::new(&source, &name(anchor), dtype)?;
    r.source.retain(|k, _| k.starts_with(prefix));
    let dtype = r.dtype;
    let patch = r.linear(
        &name("patch_embedder.patch_embedding"),
        h,
        patch_width,
        false,
    )?;
    let position_table = r.take(
        &name("patch_embedder.position_embedding_table.weight"),
        &[table, h],
    )?;
    let pre_norm = layer_norm(&mut r, &name("ln_pre"), h)?;
    let post_norm = layer_norm(&mut r, &name("ln_post"), h)?;
    let blocks = layers
        .into_iter()
        .enumerate()
        .map(|(i, layer)| {
            let stem = |role| format!("{prefix}layers.{i}.{role}");
            let attention = Attention {
                qkv: AttentionWeights::Separate {
                    query: r.linear(&stem("attn.q_proj"), h, h, true)?,
                    key: r.linear(&stem("attn.k_proj"), h, h, true)?,
                    value: r.linear(&stem("attn.v_proj"), h, h, true)?,
                },
                output: r.linear(&stem("attn.proj"), h, h, true)?,
            };
            Ok(AxialPatchBlock {
                windowed: layer == Layer::WindowAttention,
                block: Block {
                    attention_norm: layer_norm(&mut r, &stem("norm1"), h)?,
                    attention,
                    mlp_norm: layer_norm(&mut r, &stem("norm2"), h)?,
                    up: r.linear(&stem("mlp.fc1"), inner, h, true)?,
                    down: r.linear(&stem("mlp.fc2"), h, inner, true)?,
                    activation,
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        r.source.is_empty(),
        "unexpected Muse vision tensor {:?}; restore the original tower",
        r.source.keys().next()
    );
    let tower = AxialPatchEncoder {
        patch_width,
        width: h,
        heads,
        merge,
        epsilon,
        theta,
        dtype,
        patch,
        position_table,
        pre_norm,
        blocks,
        post_norm,
        tensors: r.bindings,
    };
    let graph = tower
        .build(options.graph_limits)
        .context("build the standard ONNX Muse packed vision graph")?;
    let (artifact, weights) = bind_component(
        key,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMuseVision {
        graph: artifact.into_parts().0,
        weights,
        layout,
        dtype,
    })
}
