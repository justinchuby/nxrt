//! Eval-logit import for SegformerForImageClassification.
//!
//! Topology and legacy renames follow Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, spatial_projection};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::spatial_reduction_vision::{
        ChannelNorm, SpatialAttention, SpatialBlock, SpatialMlp, SpatialReduction,
        SpatialReductionVision, SpatialStage,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("segformer").with_vision(prepare);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    num_encoder_blocks: Option<usize>,
    num_hidden_layers: Option<usize>,
    depths: Option<Vec<usize>>,
    sr_ratios: Option<Vec<usize>>,
    hidden_sizes: Option<Vec<usize>>,
    patch_sizes: Option<Vec<usize>>,
    strides: Option<Vec<usize>>,
    num_attention_heads: Option<Vec<usize>>,
    mlp_ratios: Option<Vec<usize>>,
    hidden_act: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    // Both final layouts are flattened to the same sequence before pooling.
    #[serde(rename = "reshape_last_stage")]
    _reshape_last_stage: Option<bool>,
    // The pinned implementation uses nn.LayerNorm's default, not this config field.
    #[serde(rename = "layer_norm_eps")]
    _layer_norm_eps: Option<f64>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<f64>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<f64>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<f64>,
    #[serde(rename = "drop_path_rate")]
    _drop_path_rate: Option<f64>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<f64>,
    #[serde(rename = "decoder_hidden_size")]
    _decoder_hidden_size: Option<usize>,
    #[serde(rename = "semantic_loss_ignore_index")]
    _semantic_loss_ignore_index: Option<i64>,
    #[serde(rename = "downsampling_rates")]
    _downsampling_rates: Option<Vec<usize>>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<bool>,
}

struct Stage {
    depth: usize,
    width: usize,
    patch: usize,
    stride: usize,
    reduction: usize,
    heads: usize,
    attention_width: usize,
    inner: usize,
}

fn positive_dim(n: usize) -> bool {
    n > 0 && i64::try_from(n).is_ok()
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "SegFormer import exposes classification logits only; use the image classification importer"
    );
    let c: Config = serde_json::from_slice(bytes)
        .context("read SegFormer config.json; supply the original data-only classifier config")?;
    let classifier = matches!(
        c.architectures.as_deref(),
        Some([name]) if name == "SegformerForImageClassification"
    );
    ensure!(
        c.model_type == "segformer" && classifier,
        "SegFormer import requires model_type=segformer and architectures=[\"SegformerForImageClassification\"], got {:?} / {:?}; supply the original image classifier, not a segmentation or backbone checkpoint",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.output_attentions.unwrap_or(false) && !c.output_hidden_states.unwrap_or(false),
        "SegFormer eval import exposes logits only; set output_attentions and output_hidden_states to false"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "SegFormer eval uses the original Float32 classifier weights and Float32 pixel_values; declare dtype=float32 for a genuine Float32 checkpoint, got {dtype:?} (no retyping)"
    );
    let channels = c.num_channels.unwrap_or(3);
    ensure!(
        positive_dim(channels),
        "SegFormer num_channels={channels} must be positive and fit ONNX Int64"
    );
    ensure!(
        c.num_encoder_blocks
            .zip(c.num_hidden_layers)
            .is_none_or(|(stages, alias)| stages == alias),
        "SegFormer num_encoder_blocks and its num_hidden_layers alias disagree; restore the original stage count"
    );
    let count = c.num_encoder_blocks.or(c.num_hidden_layers).unwrap_or(4);
    let depths = c.depths.unwrap_or_else(|| vec![2, 2, 2, 2]);
    let widths = c.hidden_sizes.unwrap_or_else(|| vec![32, 64, 160, 256]);
    let patches = c.patch_sizes.unwrap_or_else(|| vec![7, 3, 3, 3]);
    let strides = c.strides.unwrap_or_else(|| vec![4, 2, 2, 2]);
    let reductions = c.sr_ratios.unwrap_or_else(|| vec![8, 4, 2, 1]);
    let heads = c.num_attention_heads.unwrap_or_else(|| vec![1, 2, 5, 8]);
    let ratios = c.mlp_ratios.unwrap_or_else(|| vec![4, 4, 4, 4]);
    ensure!(
        count > 0
            && [
                &depths,
                &widths,
                &patches,
                &strides,
                &reductions,
                &heads,
                &ratios
            ]
            .iter()
            .all(|v| v.len() == count)
            && depths.iter().all(|&d| d != 0)
            && depths
                .iter()
                .try_fold(0usize, |n, &d| n.checked_add(d))
                .is_some_and(|n| n <= 512),
        "SegFormer stage count {count} must agree with depths, hidden_sizes, patch_sizes, strides, sr_ratios, num_attention_heads and mlp_ratios; supply nonempty stages with at most 512 total blocks"
    );
    let mut stages = Vec::with_capacity(count);
    for i in 0..count {
        let (width, patch, stride, reduction, heads) =
            (widths[i], patches[i], strides[i], reductions[i], heads[i]);
        ensure!(
            [width, patch, stride, reduction, heads]
                .into_iter()
                .all(positive_dim)
                && heads <= width,
            "SegFormer stage {i} has invalid hidden_size={width}, patch_size={patch}, stride={stride}, sr_ratio={reduction}, or num_attention_heads={heads}; use positive Int64 dimensions and nonzero head width"
        );
        let inner = width
            .checked_mul(ratios[i])
            .filter(|&n| positive_dim(n))
            .with_context(|| format!(
                "SegFormer stage {i} hidden_size={width} and mlp_ratio={} must yield a positive Int64 expansion width",
                ratios[i]
            ))?;
        stages.push(Stage {
            depth: depths[i],
            width,
            patch,
            stride,
            reduction,
            heads,
            attention_width: (width / heads) * heads,
            inner,
        });
    }
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" => Activation::Silu,
        value => anyhow::bail!(
            "SegFormer hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU classifier"
        ),
    };
    let labels = label_rows(
        "SegFormer",
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    Ok(Box::new(move |source| {
        let model = define(source, channels, &stages, activation, labels)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            Ok(super::VisionGeometry::spatial(model.build(limits)?))
        }))
    }))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<ChannelNorm> {
    Ok(ChannelNorm {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
    })
}

fn define(
    source: &AdmittedSafeTensors,
    pixel_channels: usize,
    geometry: &[Stage],
    activation: Activation,
    labels: usize,
) -> Result<SpatialReductionVision> {
    ensure!(
        source.tensors().count() <= 16_384,
        "SegFormer checkpoint exceeds the 16384-tensor limit; select a bounded classifier"
    );
    const MODERN: &str = "segformer.stages.0.patch_embeddings.proj.weight";
    const LEGACY: &str = "segformer.encoder.patch_embeddings.0.proj.weight";
    let modern = source.tensors().any(|(name, _)| name == MODERN);
    let legacy = source.tensors().any(|(name, _)| name == LEGACY);
    ensure!(
        modern != legacy,
        "SegFormer classifier requires exactly one original patch key ({MODERN} or {LEGACY}); restore an unmixed source namespace"
    );
    let mut roles = Roles::new(
        source,
        if modern { MODERN } else { LEGACY },
        Some(DataType::Float32),
    )?;
    let mut channels = pixel_channels;
    let mut stages = Vec::with_capacity(geometry.len());
    for (i, stage) in geometry.iter().enumerate() {
        let width = stage.width;
        let (patch, output_norm) = if modern {
            (
                format!("segformer.stages.{i}.patch_embeddings"),
                format!("segformer.stages.{i}.layer_norm"),
            )
        } else {
            (
                format!("segformer.encoder.patch_embeddings.{i}"),
                format!("segformer.encoder.layer_norm.{i}"),
            )
        };
        let patch_norm = norm(&mut roles, &format!("{patch}.layer_norm"), width)?;
        let patch = spatial_projection(
            &mut roles,
            &format!("{patch}.proj"),
            [width, channels, stage.patch, stage.patch],
            stage.stride,
            stage.patch / 2,
            1,
        )?;
        let output_norm = norm(&mut roles, &output_norm, width)?;
        let mut blocks = Vec::with_capacity(stage.depth);
        for j in 0..stage.depth {
            let root = if modern {
                format!("segformer.stages.{i}.blocks.{j}")
            } else {
                format!("segformer.encoder.block.{i}.{j}")
            };
            let key = |new, old| format!("{root}.{}", if modern { new } else { old });
            let ratio = stage.reduction;
            let reduction = if ratio > 1 {
                Some(SpatialReduction {
                    projection: spatial_projection(
                        &mut roles,
                        &key(
                            "attention.sequence_reduction.sequence_reduction",
                            "attention.self.sr",
                        ),
                        [width, width, ratio, ratio],
                        ratio,
                        0,
                        1,
                    )?,
                    norm: norm(
                        &mut roles,
                        &key(
                            "attention.sequence_reduction.layer_norm",
                            "attention.self.layer_norm",
                        ),
                        width,
                    )?,
                })
            } else {
                None
            };
            let projected = stage.attention_width;
            let inner = stage.inner;
            blocks.push(SpatialBlock {
                attention_norm: norm(&mut roles, &key("layernorm_before", "layer_norm_1"), width)?,
                attention: SpatialAttention {
                    heads: stage.heads,
                    query: roles.linear(
                        &key("attention.q_proj", "attention.self.query"),
                        projected,
                        width,
                        true,
                    )?,
                    key: roles.linear(
                        &key("attention.k_proj", "attention.self.key"),
                        projected,
                        width,
                        true,
                    )?,
                    value: roles.linear(
                        &key("attention.v_proj", "attention.self.value"),
                        projected,
                        width,
                        true,
                    )?,
                    output: roles.linear(
                        &key("attention.o_proj", "attention.output.dense"),
                        width,
                        projected,
                        true,
                    )?,
                    reduction,
                },
                mlp_norm: norm(&mut roles, &key("layernorm_after", "layer_norm_2"), width)?,
                mlp: SpatialMlp {
                    expand: roles.linear(&key("mlp.fc1", "mlp.dense1"), inner, width, true)?,
                    depthwise: spatial_projection(
                        &mut roles,
                        &format!("{root}.mlp.dwconv.dwconv"),
                        [inner, 1, 3, 3],
                        1,
                        1,
                        inner,
                    )?,
                    activation,
                    contract: roles.linear(&key("mlp.fc2", "mlp.dense2"), width, inner, true)?,
                },
            });
        }
        channels = width;
        stages.push(SpatialStage {
            patch,
            patch_norm,
            blocks,
            output_norm,
        });
    }
    let classifier = roles.linear("classifier", labels, channels, true)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SegFormer classifier tensor {name:?}; restore the original weights for the selected checkpoint namespace and geometry"
        );
    }
    Ok(SpatialReductionVision {
        pixel_channels,
        stages,
        classifier,
        epsilon: 1e-5,
        tensors: roles.bindings,
    })
}
