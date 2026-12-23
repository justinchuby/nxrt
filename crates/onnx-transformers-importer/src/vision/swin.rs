//! SwinForImageClassification at the configured input size, using Transformers
//! modeling_swin.py and conversion_mapping.py at 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{PreparedVision, Size, VisionDefinition, VisionKind, label_rows};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::shifted_window_vision::{
        AffineNorm, PatchMerge, PatchStem, ShiftedWindowClassifier, WindowBlock, WindowSize,
        WindowStage,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("swin").with_vision(prepare);

const STEM: &str = "swin.embeddings.patch_embeddings.projection";
const PATCH_NORM_EPSILON: f32 = 1e-5;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    num_channels: Option<usize>,
    embed_dim: Option<usize>,
    hidden_size: Option<usize>,
    depths: Option<Vec<usize>>,
    #[serde(alias = "num_attention_heads")]
    num_heads: Option<Vec<usize>>,
    #[serde(alias = "num_hidden_layers")]
    num_layers: Option<usize>,
    window_size: Option<usize>,
    mlp_ratio: Option<f64>,
    qkv_bias: Option<bool>,
    use_absolute_embeddings: Option<bool>,
    #[serde(alias = "path_norm")]
    patch_norm: Option<bool>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    hidden_dropout_prob: Option<f64>,
    attention_probs_dropout_prob: Option<f64>,
    drop_path_rate: Option<f64>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "encoder_stride")]
    _encoder_stride: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "out_features", alias = "_out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "out_indices", alias = "_out_indices")]
    _out_indices: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
}

struct Stage {
    width: usize,
    intermediate: usize,
    heads: usize,
    depth: usize,
    shift: usize,
}

struct Geometry {
    image: [usize; 2],
    patch: [usize; 2],
    window: WindowSize,
    channels: usize,
    stages: Vec<Stage>,
    epsilon: f32,
    activation: Activation,
    qkv_bias: bool,
    labels: usize,
}

fn size(value: Option<Size>, default: usize, max: usize, field: &str) -> Result<[usize; 2]> {
    let dims = match value.unwrap_or(Size::Scalar(default)) {
        Size::Scalar(side) => [side; 2],
        Size::Pair(dims) => dims,
    };
    ensure!(
        dims.into_iter().all(|side| (1..=max).contains(&side)),
        "Swin {field}={dims:?} needs positive sides at most {max}; use a bounded original resolution"
    );
    Ok(dims)
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "Swin imports SwinForImageClassification logits only; use the image classification importer"
    );
    let c: Config = serde_json::from_slice(bytes)
        .context("read Swin config.json; supply the original data-only classifier config")?;
    ensure!(
        c.model_type == "swin"
            && matches!(c.architectures.as_slice(), [name] if name == "SwinForImageClassification"),
        "Swin requires exactly SwinForImageClassification, got model_type={:?}, architectures={:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.use_absolute_embeddings.unwrap_or(false) && c.patch_norm.unwrap_or(true),
        "Swin requires use_absolute_embeddings=false and the original patch LayerNorm"
    );
    ensure!(
        !c.output_hidden_states.unwrap_or(false) && !c.output_attentions.unwrap_or(false),
        "Swin classification exports logits only; disable output_hidden_states and output_attentions"
    );
    for (name, value) in [
        ("hidden_dropout_prob", c.hidden_dropout_prob),
        (
            "attention_probs_dropout_prob",
            c.attention_probs_dropout_prob,
        ),
        ("drop_path_rate", c.drop_path_rate),
    ] {
        ensure!(
            value.is_none_or(|p| (0.0..=1.0).contains(&p)),
            "Swin {name}={value:?} must lie in [0,1]; restore the original inference config"
        );
    }
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "Swin currently requires explicitly declared original float32 storage and computation; got {dtype:?}; do not retype checkpoint weights"
    );
    let image = size(c.image_size, 224, 1024, "image_size")?;
    let patch = size(c.patch_size, 4, 32, "patch_size")?;
    let window =
        WindowSize::new(c.window_size.unwrap_or(7)).context("validate Swin window_size")?;
    let channels = c.num_channels.unwrap_or(3);
    ensure!(
        (1..=16).contains(&channels),
        "Swin num_channels={channels} must lie in 1..=16"
    );
    let depths = c.depths.unwrap_or_else(|| vec![2, 2, 6, 2]);
    let heads = c.num_heads.unwrap_or_else(|| vec![3, 6, 12, 24]);
    ensure!(
        (1..=8).contains(&depths.len())
            && depths.len() == heads.len()
            && c.num_layers.is_none_or(|n| n == depths.len())
            && depths.iter().all(|&d| (1..=128).contains(&d))
            && depths.iter().sum::<usize>() <= 128,
        "Swin depths={depths:?}, num_heads={heads:?}, num_layers={:?} must describe matching positive stages with at most 8 stages and 128 total blocks",
        c.num_layers
    );
    let ratio = c.mlp_ratio.unwrap_or(4.);
    let mut width = c.embed_dim.unwrap_or(96);
    let mut spatial = [image[0].div_ceil(patch[0]), image[1].div_ceil(patch[1])];
    let mut stages = Vec::with_capacity(depths.len());
    for (stage, (&depth, &heads)) in depths.iter().zip(&heads).enumerate() {
        let intermediate = (width as f64 * ratio).trunc();
        ensure!(
            (1..=4096).contains(&width)
                && heads > 0
                && width.is_multiple_of(heads)
                && (1.0..=16384.0).contains(&intermediate),
            "Swin stage {stage}: embed width {width}, num_heads={heads}, mlp_ratio={ratio} must yield evenly divided heads and a positive MLP width within 16384 (embed width at most 4096)"
        );
        let min_side = spatial[0].min(spatial[1]);
        let side = window.side();
        // The source clamps the partition size but keeps the bias table/index
        // at the configured window. A strictly smaller grid cannot use both.
        ensure!(
            min_side >= side,
            "Swin stage {stage} patch grid {spatial:?} is smaller than window_size={side}; the pinned source's configured relative bias requires the full window"
        );
        stages.push(Stage {
            width,
            intermediate: intermediate as usize,
            heads,
            depth,
            shift: if min_side == side { 0 } else { side / 2 },
        });
        if stage + 1 < depths.len() {
            width *= 2;
            spatial = spatial.map(|d| d.div_ceil(2));
        }
    }
    ensure!(
        c.hidden_size.is_none_or(|n| n == width),
        "Swin hidden_size={:?} disagrees with final stage width {width}",
        c.hidden_size
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Swin layer_norm_eps={epsilon} must be finite and positive"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "Swin hidden_act={value:?} is unsupported; restore a supported original activation"
        ),
    };
    let labels = label_rows(
        "Swin",
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    ensure!(
        labels <= 16_384,
        "Swin num_labels={labels} exceeds 16384 classifier rows"
    );
    let geometry = Geometry {
        image,
        patch,
        window,
        channels,
        stages,
        epsilon,
        activation,
        labels,
        qkv_bias: c.qkv_bias.unwrap_or(true),
    };
    Ok(Box::new(move |source| {
        let model = definition(geometry, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let dims = model.pixel_dimensions();
            let (graph, labels) = model.build(limits)?;
            Ok(super::VisionGeometry::projected(graph, dims, None, labels))
        }))
    }))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize, epsilon: f32) -> Result<AffineNorm> {
    Ok(AffineNorm {
        weight: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
        epsilon,
    })
}

fn check_legacy_index(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    name: &str,
    window: WindowSize,
) -> Result<()> {
    let Some(tensor) = roles.source.remove(name) else {
        return Ok(());
    };
    let tokens = window.tokens();
    ensure!(
        tensor.dtype == DataType::Int64
            && (tensor.shape == [tokens, tokens] || tensor.shape == [tokens * tokens]),
        "Swin relative index {name:?} must be Int64 with {tokens}x{tokens} canonical indices"
    );
    let bytes = source
        .tensor_bytes(name)
        .with_context(|| format!("read mapped Swin relative index {name:?}"))?;
    ensure!(
        bytes.len() == tokens * tokens * 8
            && bytes
                .chunks_exact(8)
                .zip(window.relative_position_indices())
                .all(|(stored, index)| stored == index.to_le_bytes()),
        "Swin relative index {name:?} does not match the configured window; restore the canonical buffer"
    );
    Ok(())
}

fn definition(g: Geometry, source: &AdmittedSafeTensors) -> Result<ShiftedWindowClassifier> {
    ensure!(
        source.tensors().count() <= 16_384,
        "Swin checkpoint exceeds 16384 tensors; supply a bounded classifier checkpoint"
    );
    let mut roles = Roles::new(source, &format!("{STEM}.weight"), Some(DataType::Float32))?;
    let [ph, pw] = g.patch;
    let stem_width = g.stages[0].width;
    let stem = PatchStem {
        size: g.patch,
        channels: g.channels,
        width: stem_width,
        weight: roles.take(&format!("{STEM}.weight"), &[stem_width, g.channels, ph, pw])?,
        bias: roles.take(&format!("{STEM}.bias"), &[stem_width])?,
        norm: norm(
            &mut roles,
            "swin.embeddings.norm",
            stem_width,
            PATCH_NORM_EPSILON,
        )?,
    };
    let mut stages = Vec::with_capacity(g.stages.len());
    for (i, stage) in g.stages.iter().enumerate() {
        let width = stage.width;
        let root = format!("swin.encoder.layers.{i}");
        let mut blocks = Vec::with_capacity(stage.depth);
        for j in 0..stage.depth {
            let block = format!("{root}.blocks.{j}");
            let path = |name| format!("{block}.{name}");
            // Pinned Transformers renames these roles on load. Bind whichever
            // original namespace exists; a mixed block leaves unexpected keys.
            let modern = roles
                .source
                .contains_key(path("attention.q_proj.weight").as_str());
            let [q, k, v, out, bias, up, down] = if modern {
                [
                    "attention.q_proj",
                    "attention.k_proj",
                    "attention.v_proj",
                    "attention.o_proj",
                    "attention.relative_position_bias.relative_position_bias_table",
                    "mlp.fc1",
                    "mlp.fc2",
                ]
            } else {
                [
                    "attention.self.query",
                    "attention.self.key",
                    "attention.self.value",
                    "attention.output.dense",
                    "attention.self.relative_position_bias_table",
                    "intermediate.dense",
                    "output.dense",
                ]
            };
            for index in [
                "attention.self.relative_position_index",
                "attention.relative_position_bias.relative_position_index",
            ] {
                check_legacy_index(&mut roles, source, &path(index), g.window)?;
            }
            blocks.push(WindowBlock {
                shift: if j % 2 == 0 { 0 } else { stage.shift },
                pre_attention: norm(&mut roles, &path("layernorm_before"), width, g.epsilon)?,
                qkv: [
                    roles.linear(&path(q), width, width, g.qkv_bias)?,
                    roles.linear(&path(k), width, width, g.qkv_bias)?,
                    roles.linear(&path(v), width, width, g.qkv_bias)?,
                ],
                out: roles.linear(&path(out), width, width, true)?,
                relative_bias: roles.take(&path(bias), &[g.window.bias_rows(), stage.heads])?,
                pre_mlp: norm(&mut roles, &path("layernorm_after"), width, g.epsilon)?,
                expand: roles.linear(&path(up), stage.intermediate, width, true)?,
                contract: roles.linear(&path(down), width, stage.intermediate, true)?,
            });
        }
        let merge = if let Some(next) = g.stages.get(i + 1) {
            Some(PatchMerge {
                norm: norm(
                    &mut roles,
                    &format!("{root}.downsample.norm"),
                    4 * width,
                    PATCH_NORM_EPSILON,
                )?,
                reduction: roles.linear(
                    &format!("{root}.downsample.reduction"),
                    next.width,
                    4 * width,
                    false,
                )?,
            })
        } else {
            None
        };
        stages.push(WindowStage {
            heads: stage.heads,
            blocks,
            merge,
        });
    }
    let width = g.stages[g.stages.len() - 1].width;
    let final_norm = norm(&mut roles, "swin.layernorm", width, g.epsilon)?;
    let classifier = roles.linear("classifier", g.labels, width, true)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected Swin tensor {name:?}; restore the original classifier weights and a single projection namespace per block"
        );
    }
    Ok(ShiftedWindowClassifier {
        image: g.image,
        window: g.window,
        stem,
        stages,
        activation: g.activation,
        final_norm,
        classifier,
        tensors: roles.bindings,
    })
}
