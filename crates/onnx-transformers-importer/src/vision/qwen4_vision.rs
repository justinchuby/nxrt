//! Packed learned-grid vision towers for Qwen3.5 and Qwen4.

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
    models::grid_rotary_vision::{
        GridRotaryActivation, GridRotaryBlock, GridRotaryLayout, GridRotaryMerger, GridRotaryNorm,
        GridRotaryPositioned, GridRotaryVision,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const ENTRY: &str = "import_qwen4_vision_checkpoint";
pub(crate) const DENSE: FamilyRegistration =
    FamilyRegistration::new("qwen4").with_explicit_component(ENTRY);
pub(crate) const MOE: FamilyRegistration =
    FamilyRegistration::new("qwen4_moe").with_explicit_component(ENTRY);
pub(crate) const EXP: FamilyRegistration =
    FamilyRegistration::new("qwen4_exp").with_explicit_component(ENTRY);
pub(crate) const DENSE_VISION: FamilyRegistration =
    FamilyRegistration::new("qwen4_vision").with_explicit_component(ENTRY);
pub(crate) const MOE_VISION: FamilyRegistration =
    FamilyRegistration::new("qwen4_moe_vision").with_explicit_component(ENTRY);
pub(crate) const EXP_VISION: FamilyRegistration =
    FamilyRegistration::new("qwen4_exp_vision").with_explicit_component(ENTRY);
pub(crate) const ENTRY_35: &str = "import_qwen3_5_vision_checkpoint";
pub(crate) const QWEN35_VISION: FamilyRegistration =
    FamilyRegistration::new("qwen3_5_vision").with_explicit_component(ENTRY_35);
pub(crate) const QWEN35_MOE: FamilyRegistration =
    FamilyRegistration::new("qwen3_5_moe").with_explicit_component(ENTRY_35);
pub(crate) const QWEN35_MOE_VISION: FamilyRegistration =
    FamilyRegistration::new("qwen3_5_moe_vision").with_explicit_component(ENTRY_35);

struct Family {
    parent: &'static str,
    vision: &'static str,
    class: &'static str,
    output: usize,
    legacy_parent_vision_type: bool,
}

const QWEN4: [Family; 3] = [
    Family {
        parent: "qwen4",
        vision: "qwen4_vision",
        class: "Qwen4",
        output: 2048,
        legacy_parent_vision_type: false,
    },
    Family {
        parent: "qwen4_moe",
        vision: "qwen4_moe_vision",
        class: "Qwen4Moe",
        output: 2048,
        legacy_parent_vision_type: false,
    },
    Family {
        parent: "qwen4_exp",
        vision: "qwen4_exp_vision",
        class: "Qwen4Exp",
        output: 3584,
        legacy_parent_vision_type: true,
    },
];

const QWEN35: [Family; 2] = [
    Family {
        parent: "qwen3_5",
        vision: "qwen3_5_vision",
        class: "Qwen3_5",
        output: 3584,
        legacy_parent_vision_type: true,
    },
    Family {
        parent: "qwen3_5_moe",
        vision: "qwen3_5_moe_vision",
        class: "Qwen3_5Moe",
        output: 3584,
        legacy_parent_vision_type: true,
    },
];

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Config,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    #[serde(alias = "num_hidden_layers")]
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    #[serde(alias = "num_attention_heads")]
    num_heads: usize,
    head_dim: Option<usize>,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    out_hidden_size: Option<usize>,
    num_position_embeddings: usize,
    hidden_act: String,
    deepstack_visual_indexes: Vec<usize>,
    rope_parameters: Option<Rope>,
    rope_theta: Option<f32>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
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
            model_type: None,
            architectures: None,
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            head_dim: None,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: None,
            num_position_embeddings: 2304,
            hidden_act: "gelu_pytorch_tanh".into(),
            deepstack_visual_indexes: Vec::new(),
            rope_parameters: None,
            rope_theta: None,
            output_hidden_states: None,
            output_attentions: None,
            dtype: None,
            torch_dtype: None,
            _initializer_range: None,
            _transformers_version: None,
            _name_or_path: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

struct Geometry {
    layout: GridRotaryLayout,
    side: usize,
    theta: f32,
    activation: GridRotaryActivation,
    qkv: usize,
    merged: usize,
}

fn extent(role: &str, dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| format!("Qwen vision {role} {dims:?} needs a positive Int64 product; restore the original tower geometry"))
}

impl Config {
    fn geometry(&self, family: &Family) -> Result<Geometry> {
        ensure!(
            self.architectures.as_deref().is_none_or(
                |a| matches!(a, [name] if name == &format!("{}VisionModel", family.class))
            ),
            "expected original {}VisionModel, got {:?}",
            family.class,
            self.architectures
        );
        ensure!(
            self.deepstack_visual_indexes.is_empty()
                && self.output_hidden_states != Some(true)
                && self.output_attentions != Some(true),
            "Qwen vision exports the final patch and merger features; use the original tower without DeepStack or optional diagnostics"
        );
        let hidden = self.hidden_size;
        let heads = self.num_heads;
        ensure!(
            heads > 0
                && hidden >= heads
                && hidden.is_multiple_of(heads)
                && (hidden / heads).is_multiple_of(4)
                && self.head_dim.is_none_or(|d| d == 0 || d == hidden / heads)
                && (1..=512).contains(&self.depth),
            "Qwen vision requires positive heads of width divisible by four and depth in 1..=512; got hidden_size={hidden}, num_heads={heads}, head_dim={:?}, depth={}",
            self.head_dim,
            self.depth
        );
        let side = self.num_position_embeddings.isqrt();
        ensure!(
            side > 0 && side * side == self.num_position_embeddings,
            "Qwen vision num_position_embeddings={} must describe an original nonempty square position table",
            self.num_position_embeddings
        );
        let rope = self.rope_parameters.as_ref();
        let nested_theta = rope.and_then(|r| r.rope_theta);
        let theta = nested_theta.or(self.rope_theta).unwrap_or(10_000.);
        ensure!(
            rope.and_then(|r| r.rope_type.as_deref())
                .is_none_or(|r| r == "axial")
                && nested_theta
                    .zip(self.rope_theta)
                    .is_none_or(|(a, b)| a == b)
                && theta.is_finite()
                && theta > 0.,
            "Qwen vision needs one consistent unscaled axial RoPE definition with positive finite theta"
        );
        let activation = GridRotaryActivation::Standard(match self.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
            other => anyhow::bail!(
                "Qwen vision hidden_act={other:?} is unsupported; supply an original GELU vision checkpoint"
            ),
        });
        let patch_width = extent(
            "flattened patch",
            &[
                self.in_channels,
                self.temporal_patch_size,
                self.patch_size,
                self.patch_size,
            ],
        )?;
        let output_width = extent(
            "out_hidden_size",
            &[self.out_hidden_size.unwrap_or(family.output)],
        )?;
        extent("intermediate_size", &[self.intermediate_size])?;
        let merged = extent(
            "merged patch width",
            &[hidden, self.spatial_merge_size, self.spatial_merge_size],
        )?;
        let qkv = extent("fused QKV rows", &[3, hidden])?;
        Ok(Geometry {
            layout: GridRotaryLayout {
                patch_width,
                hidden_width: hidden,
                output_width,
                heads,
                spatial_merge: self.spatial_merge_size,
            },
            side,
            theta,
            activation,
            qkv,
            merged,
        })
    }
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<GridRotaryNorm> {
    Ok(GridRotaryNorm {
        weight: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
    })
}

fn bind(
    config: Config,
    g: Geometry,
    source: &AdmittedSafeTensors,
    parent: bool,
    dtype: Option<DataType>,
) -> Result<(GridRotaryVision, GridRotaryPositioned)> {
    const PATCH: &str = "patch_embed.proj.weight";
    let prefix = if parent {
        let mut prefixes = ["model.visual.", "visual."].into_iter().filter(|prefix| {
            let key = format!("{prefix}{PATCH}");
            source.tensors().any(|(name, _)| name == key)
        });
        let (Some(prefix), None) = (prefixes.next(), prefixes.next()) else {
            anyhow::bail!(
                "Qwen vision needs exactly one original model.visual.{PATCH} or visual.{PATCH}; restore an unambiguous vision tower"
            );
        };
        prefix
    } else {
        ""
    };
    let key = |role: &str| format!("{prefix}{role}");
    let mut roles = Roles::new(source, &key(PATCH), dtype)?;
    roles.source.retain(|name, _| name.starts_with(prefix));
    ensure!(
        roles.source.len() <= 16_384,
        "Qwen vision checkpoint exceeds the 16384-tensor limit; supply the original tower"
    );
    let hidden = g.layout.hidden_width;
    let patch_weight = roles.take(
        &key(PATCH),
        &[
            hidden,
            config.in_channels,
            config.temporal_patch_size,
            config.patch_size,
            config.patch_size,
        ],
    )?;
    roles
        .bindings
        .get_mut(&patch_weight)
        .context("resolve the original Qwen patch projection")?
        .logical_shape = vec![hidden, g.layout.patch_width];
    let positioned = GridRotaryPositioned {
        patch_bias: roles.take(&key("patch_embed.proj.bias"), &[hidden])?,
        positions: roles.take(
            &key("pos_embed.weight"),
            &[config.num_position_embeddings, hidden],
        )?,
        side: g.side,
    };
    let blocks = (0..config.depth)
        .map(|i| {
            let role = |name| key(&format!("blocks.{i}.{name}"));
            Ok(GridRotaryBlock {
                attention_norm: norm(&mut roles, &role("norm1"), hidden)?,
                qkv: roles.linear(&role("attn.qkv"), g.qkv, hidden, true)?,
                attention_out: roles.linear(&role("attn.proj"), hidden, hidden, true)?,
                mlp_norm: norm(&mut roles, &role("norm2"), hidden)?,
                mlp_in: roles.linear(
                    &role("mlp.linear_fc1"),
                    config.intermediate_size,
                    hidden,
                    true,
                )?,
                mlp_out: roles.linear(
                    &role("mlp.linear_fc2"),
                    hidden,
                    config.intermediate_size,
                    true,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let merger = GridRotaryMerger {
        norm: norm(&mut roles, &key("merger.norm"), hidden)?,
        mlp_in: roles.linear(&key("merger.linear_fc1"), g.merged, g.merged, true)?,
        mlp_out: roles.linear(
            &key("merger.linear_fc2"),
            g.layout.output_width,
            g.merged,
            true,
        )?,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected Qwen vision tensor {:?}; restore the original packed vision roles",
        roles.source.keys().next()
    );
    Ok((
        GridRotaryVision {
            layout: g.layout,
            patch_weight,
            block_activation: g.activation,
            norm_epsilon: 1e-6,
            rotary_theta: g.theta,
            dtype: roles.dtype,
            blocks,
            merger,
            tensors: roles.bindings,
        },
        positioned,
    ))
}

pub struct ImportedQwen4Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: GridRotaryLayout,
    pub output_dtype: DataType,
}

/// Import the vision component from a standalone or parent Qwen4 checkpoint.
/// Feed Float32 CTHW patch rows in merge-block order and Int64 `grid_thw`.
/// Validate request geometry and the padded attention budget with `layout.validate_inputs`.
pub fn import_qwen4_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQwen4Vision> {
    let (graph, weights, layout, output_dtype) =
        import_vision(directory, admission, options, &QWEN4, "Qwen4")?;
    Ok(ImportedQwen4Vision {
        graph,
        weights,
        layout,
        output_dtype,
    })
}

pub struct ImportedQwen3_5Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: GridRotaryLayout,
    pub output_dtype: DataType,
}

/// Import a Qwen3.5 or Qwen3.5-MoE packed vision tower without its text decoder.
/// Feed Float32 CTHW patches in merge-block order and Int64 `grid_thw`.
/// Use `layout.validate_inputs` to check the geometry and attention budget.
pub fn import_qwen3_5_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQwen3_5Vision> {
    let (graph, weights, layout, output_dtype) =
        import_vision(directory, admission, options, &QWEN35, "Qwen3.5")?;
    Ok(ImportedQwen3_5Vision {
        graph,
        weights,
        layout,
        output_dtype,
    })
}

fn import_vision(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    families: &[Family],
    name: &str,
) -> Result<(Graph, Arc<WeightStore>, GridRotaryLayout, DataType)> {
    ensure!(
        options.context_limit.is_none(),
        "{name} vision does not take a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let family = families.iter().find(|f| f.parent == identity.model_type || f.vision == identity.model_type)
        .with_context(|| format!("{name} vision does not recognize model_type={:?}; supply an original {name} vision or parent config", identity.model_type))?;
    let parent = identity.model_type == family.parent;
    let (config, parent_dtype) = if parent {
        let p: Parent = serde_json::from_slice(&bytes)
            .with_context(|| format!("read the original {name} vision_config"))?;
        ensure!(p.architectures.as_deref().is_none_or(|classes| matches!(classes, [class]
            if class == &format!("{}Model", family.class) || class == &format!("{}ForConditionalGeneration", family.class))),
            "unsupported {name} parent architectures {:?}; supply an original {} multimodal checkpoint", p.architectures, family.class);
        ensure!(
            p.vision_config
                .model_type
                .as_deref()
                .is_none_or(|id| id == family.vision
                    || (family.legacy_parent_vision_type && id == family.parent)),
            "{name} parent {:?} has unexpected vision model_type {:?}; restore vision_config for {}",
            family.parent,
            p.vision_config.model_type,
            family.vision
        );
        (
            p.vision_config,
            declared_dtype(p.dtype.as_deref(), p.torch_dtype.as_deref())?,
        )
    } else {
        (
            serde_json::from_slice(&bytes).with_context(|| {
                format!("read {name} standalone vision config; scalar patch sizes are required")
            })?,
            None,
        )
    };
    let g = config.geometry(family)?;
    let dtype =
        declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?.or(parent_dtype);
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (model, positioned) = bind(config, g, &source, parent, dtype)?;
    let graph = model.build_positioned(&positioned, options.graph_limits)
        .with_context(|| format!("build the standard ONNX {name} learned-grid vision tower; verify patch and merger geometry"))?;
    let (artifact, weights) = bind_component(
        family.vision,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights, model.layout, model.dtype))
}
