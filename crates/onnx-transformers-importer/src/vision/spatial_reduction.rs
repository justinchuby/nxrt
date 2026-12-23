//! Eval import for SegFormer and PVT v2 spatial-reduction checkpoints.
//!
//! Topology and legacy renames follow Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

mod segmentation;

use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, spatial_projection};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::spatial_reduction_vision::{
        AdaptiveSpatialReduction, ChannelNorm, SpatialAttention, SpatialBlock,
        SpatialFeatureLayout, SpatialMlp, SpatialReduction, SpatialReductionVision, SpatialStage,
        SpatialVisionOutput,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const SEGFORMER: FamilyRegistration = FamilyRegistration::new(SEGFORMER_SOURCE.key)
    .with_vision(|bytes, kind| prepare(bytes, kind, SEGFORMER_SOURCE));
pub(crate) const PVT_V2: FamilyRegistration = FamilyRegistration::new(PVT_V2_SOURCE.key)
    .with_vision(|bytes, kind| prepare(bytes, kind, PVT_V2_SOURCE));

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
    reshape_last_stage: Option<bool>,
    layer_norm_eps: Option<f32>,
    qkv_bias: Option<bool>,
    linear_attention: Option<bool>,
    #[serde(rename = "image_size")]
    _image_size: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "out_features", alias = "_out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "out_indices", alias = "_out_indices")]
    _out_indices: Option<IgnoredAny>,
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
    decoder_hidden_size: Option<usize>,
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
    reduction: Reduction,
    heads: usize,
    attention_width: usize,
    inner: usize,
}

#[derive(Clone, Copy)]
enum Reduction {
    Full,
    Strided(usize),
    Adaptive,
}

#[derive(Clone, Copy)]
struct Profile {
    key: &'static str,
    family: &'static str,
    encoder: &'static str,
    classifier: &'static str,
    layouts: &'static [Layout],
    default_ratios: [usize; 4],
    configurable_norm: bool,
    configurable_qkv_bias: bool,
    full_width_heads: bool,
    supports_adaptive_attention: bool,
    supports_token_features: bool,
}

const SEGFORMER_SOURCE: Profile = Profile {
    key: "segformer",
    family: "SegFormer",
    encoder: "SegformerModel",
    classifier: "SegformerForImageClassification",
    layouts: &[SEGFORMER_CURRENT, SEGFORMER_LEGACY],
    default_ratios: [4; 4],
    configurable_norm: false,
    configurable_qkv_bias: false,
    full_width_heads: false,
    supports_adaptive_attention: false,
    supports_token_features: true,
};

const PVT_V2_SOURCE: Profile = Profile {
    key: "pvt_v2",
    family: "PVT v2",
    encoder: "PvtV2Model",
    classifier: "PvtV2ForImageClassification",
    layouts: &[PVT_V2_LAYOUT],
    default_ratios: [8, 8, 4, 4],
    configurable_norm: true,
    configurable_qkv_bias: true,
    full_width_heads: true,
    supports_adaptive_attention: true,
    supports_token_features: false,
};

struct Layout {
    patch: fn(usize) -> String,
    norm: fn(usize) -> String,
    block: fn(usize, usize) -> String,
    block_norms: [&'static str; 2],
    attention: [&'static str; 4],
    reduction: [&'static str; 2],
    mlp: [&'static str; 2],
}

const SEGFORMER_CURRENT: Layout = Layout {
    patch: |i| format!("stages.{i}.patch_embeddings"),
    norm: |i| format!("stages.{i}.layer_norm"),
    block: |i, j| format!("stages.{i}.blocks.{j}"),
    block_norms: ["layernorm_before", "layernorm_after"],
    attention: [
        "attention.q_proj",
        "attention.k_proj",
        "attention.v_proj",
        "attention.o_proj",
    ],
    reduction: [
        "attention.sequence_reduction.sequence_reduction",
        "attention.sequence_reduction.layer_norm",
    ],
    mlp: ["mlp.fc1", "mlp.fc2"],
};

const SEGFORMER_LEGACY: Layout = Layout {
    patch: |i| format!("encoder.patch_embeddings.{i}"),
    norm: |i| format!("encoder.layer_norm.{i}"),
    block: |i, j| format!("encoder.block.{i}.{j}"),
    block_norms: ["layer_norm_1", "layer_norm_2"],
    attention: [
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
    ],
    reduction: ["attention.self.sr", "attention.self.layer_norm"],
    mlp: ["mlp.dense1", "mlp.dense2"],
};

const PVT_V2_LAYOUT: Layout = Layout {
    patch: |i| format!("encoder.layers.{i}.patch_embedding"),
    norm: |i| format!("encoder.layers.{i}.layer_norm"),
    block: |i, j| format!("encoder.layers.{i}.blocks.{j}"),
    block_norms: ["layer_norm_1", "layer_norm_2"],
    attention: [
        "attention.query",
        "attention.key",
        "attention.value",
        "attention.proj",
    ],
    reduction: ["attention.spatial_reduction", "attention.layer_norm"],
    mlp: ["mlp.dense1", "mlp.dense2"],
};

struct Geometry {
    pixel_channels: usize,
    stages: Vec<Stage>,
    activation: Activation,
    output: SourceOutput,
    epsilon: f32,
    qkv_bias: bool,
}

#[derive(Clone, Copy)]
enum SourceOutput {
    Classification(usize),
    Features {
        classifier_labels: Option<usize>,
        layout: SpatialFeatureLayout,
    },
    Segmentation {
        labels: usize,
        decoder_width: usize,
    },
}

impl SourceOutput {
    fn wrapped(self) -> bool {
        match self {
            Self::Classification(_) | Self::Segmentation { .. } => true,
            Self::Features {
                classifier_labels, ..
            } => classifier_labels.is_some(),
        }
    }
}

fn positive_dim(n: usize) -> bool {
    n > 0 && i64::try_from(n).is_ok()
}

fn prepare(bytes: &[u8], kind: VisionKind, profile: Profile) -> Result<PreparedVision> {
    let task = match kind {
        VisionKind::Classification => Task::Classification,
        VisionKind::Features => Task::Features,
    };
    prepare_task(bytes, task, profile)
}

pub(super) fn prepare_segformer_segmentation(bytes: &[u8]) -> Result<PreparedVision> {
    prepare_task(bytes, Task::Segmentation, SEGFORMER_SOURCE)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Classification,
    Features,
    Segmentation,
}

fn prepare_task(bytes: &[u8], task: Task, profile: Profile) -> Result<PreparedVision> {
    let family = profile.family;
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {family} config.json; supply the original data-only vision config")
    })?;
    let classifier = matches!(
        c.architectures.as_deref(),
        Some([name]) if name == profile.classifier
    );
    let base = matches!(c.architectures.as_deref(), Some([name]) if name == profile.encoder);
    let segmentation_class = "SegformerForSemanticSegmentation";
    let admissible = match task {
        Task::Classification => classifier,
        Task::Features => classifier || base,
        Task::Segmentation => {
            matches!(c.architectures.as_deref(), Some([name]) if name == segmentation_class)
        }
    };
    ensure!(
        c.model_type == profile.key && admissible,
        "{family} import requires model_type={} and architecture {}, got {:?} / {:?}; use the importer for the checkpoint's original task",
        profile.key,
        match task {
            Task::Classification => format!("{} (image classifier)", profile.classifier),
            Task::Features => format!("{} or {}", profile.encoder, profile.classifier),
            Task::Segmentation => segmentation_class.to_owned(),
        },
        c.model_type,
        c.architectures
    );
    ensure!(
        task != Task::Segmentation || c.reshape_last_stage != Some(false),
        "SegFormer segmentation requires reshape_last_stage=true so the decode head receives spatial feature maps; supply the original segmentation checkpoint"
    );
    ensure!(
        !c.output_attentions.unwrap_or(false) && !c.output_hidden_states.unwrap_or(false),
        "{family} eval import exposes logits only or final features; set output_attentions and output_hidden_states to false"
    );
    let adaptive = c.linear_attention.unwrap_or(false);
    ensure!(
        !adaptive || profile.supports_adaptive_attention,
        "{family} does not use adaptive pooling for linear_attention=true; restore the original attention configuration"
    );
    let qkv_bias = c.qkv_bias.unwrap_or(true);
    ensure!(
        profile.configurable_qkv_bias || qkv_bias,
        "{family} always uses biased query, key, and value projections; restore the original QKV configuration"
    );
    // SegFormer uses nn.LayerNorm's default rather than its serialized field.
    let epsilon = if profile.configurable_norm {
        c.layer_norm_eps.unwrap_or(1e-6)
    } else {
        1e-5
    };
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{family} layer_norm_eps={epsilon} must be finite and positive; restore the original normalization configuration"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "{family} eval uses the original Float32 weights and Float32 pixel_values; declare dtype=float32 for a genuine Float32 checkpoint, got {dtype:?} (no retyping)"
    );
    let channels = c.num_channels.unwrap_or(3);
    ensure!(
        positive_dim(channels),
        "{family} num_channels={channels} must be positive and fit ONNX Int64"
    );
    ensure!(
        c.num_encoder_blocks
            .zip(c.num_hidden_layers)
            .is_none_or(|(stages, alias)| stages == alias),
        "{family} num_encoder_blocks and its num_hidden_layers alias disagree; restore the original stage count"
    );
    let count = c.num_encoder_blocks.or(c.num_hidden_layers).unwrap_or(4);
    let depths = c.depths.unwrap_or_else(|| vec![2, 2, 2, 2]);
    let widths = c.hidden_sizes.unwrap_or_else(|| vec![32, 64, 160, 256]);
    let patches = c.patch_sizes.unwrap_or_else(|| vec![7, 3, 3, 3]);
    let strides = c.strides.unwrap_or_else(|| vec![4, 2, 2, 2]);
    let reductions = c.sr_ratios.unwrap_or_else(|| vec![8, 4, 2, 1]);
    let heads = c.num_attention_heads.unwrap_or_else(|| vec![1, 2, 5, 8]);
    let ratios = c
        .mlp_ratios
        .unwrap_or_else(|| profile.default_ratios.into());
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
        "{family} stage count {count} must agree with depths, hidden_sizes, patch_sizes, strides, sr_ratios, num_attention_heads and mlp_ratios; supply nonempty stages with at most 512 total blocks"
    );
    let mut stages = Vec::with_capacity(count);
    for i in 0..count {
        let (width, patch, stride, reduction, heads) =
            (widths[i], patches[i], strides[i], reductions[i], heads[i]);
        ensure!(
            [width, patch, stride, heads].into_iter().all(positive_dim)
                && heads <= width
                && (adaptive || positive_dim(reduction)),
            "{family} stage {i} has invalid hidden_size={width}, patch_size={patch}, stride={stride}, sr_ratio={reduction}, or num_attention_heads={heads}; use positive Int64 dimensions and nonzero head width"
        );
        ensure!(
            !profile.full_width_heads || width.is_multiple_of(heads),
            "{family} stage {i} hidden_size={width} must be divisible by num_attention_heads={heads}; restore the original head geometry"
        );
        let inner = width
            .checked_mul(ratios[i])
            .filter(|&n| positive_dim(n))
            .with_context(|| format!(
                "{family} stage {i} hidden_size={width} and mlp_ratio={} must yield a positive Int64 expansion width",
                ratios[i]
            ))?;
        stages.push(Stage {
            depth: depths[i],
            width,
            patch,
            stride,
            reduction: if adaptive {
                Reduction::Adaptive
            } else if reduction > 1 {
                Reduction::Strided(reduction)
            } else {
                Reduction::Full
            },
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
            "{family} hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU classifier"
        ),
    };
    let labels = (classifier || task == Task::Segmentation)
        .then(|| {
            label_rows(
                family,
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let output = match (task, labels) {
        (Task::Classification, Some(labels)) => SourceOutput::Classification(labels),
        (Task::Features, classifier_labels) => SourceOutput::Features {
            classifier_labels,
            layout: if profile.supports_token_features && c.reshape_last_stage == Some(false) {
                SpatialFeatureLayout::Tokens
            } else {
                SpatialFeatureLayout::Nchw
            },
        },
        (Task::Segmentation, Some(labels)) => {
            let decoder_width = c.decoder_hidden_size.unwrap_or(256);
            ensure!(
                positive_dim(decoder_width)
                    && decoder_width.checked_mul(count).is_some_and(positive_dim),
                "SegFormer decoder_hidden_size={decoder_width} and {count} stages must give a positive Int64 fusion width; restore the original decode head geometry"
            );
            SourceOutput::Segmentation {
                labels,
                decoder_width,
            }
        }
        (_, None) => anyhow::bail!("{family} prediction requires the original label head"),
    };
    let geometry = Geometry {
        pixel_channels: channels,
        stages,
        activation,
        output,
        epsilon,
        qkv_bias,
    };
    Ok(Box::new(move |source| {
        let model = define(source, geometry, profile)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let graph = model.build(limits)?;
            Ok(match output {
                SourceOutput::Features {
                    layout: SpatialFeatureLayout::Tokens,
                    ..
                } => super::VisionGeometry::dynamic_tokens(graph),
                _ => super::VisionGeometry::spatial(graph),
            })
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
    geometry: Geometry,
    profile: Profile,
) -> Result<SpatialReductionVision> {
    let family = profile.family;
    ensure!(
        source.tensors().count() <= 16_384,
        "{family} checkpoint exceeds the 16384-tensor limit; select a smaller original model"
    );
    let original_name = |name: String| {
        if geometry.output.wrapped() {
            format!("{}.{name}", profile.key)
        } else {
            name
        }
    };
    let patch_key = |layout: &Layout| original_name(format!("{}.proj.weight", (layout.patch)(0)));
    let mut matches = profile.layouts.iter().filter_map(|layout| {
        let key = patch_key(layout);
        source
            .tensors()
            .any(|(name, _)| name == key)
            .then_some((layout, key))
    });
    let (layout, key) = matches.next().filter(|_| matches.next().is_none()).with_context(|| {
        let expected = profile.layouts.iter().map(patch_key).collect::<Vec<_>>();
        format!("{family} requires exactly one original patch key from {expected:?}; restore an unmixed source namespace")
    })?;
    let mut roles = Roles::new(source, &key, Some(DataType::Float32))?;
    let mut channels = geometry.pixel_channels;
    let mut stages = Vec::with_capacity(geometry.stages.len());
    for (i, stage) in geometry.stages.iter().enumerate() {
        let width = stage.width;
        let patch = original_name((layout.patch)(i));
        let patch_norm = norm(&mut roles, &format!("{patch}.layer_norm"), width)?;
        let patch = spatial_projection(
            &mut roles,
            &format!("{patch}.proj"),
            [width, channels, stage.patch, stage.patch],
            stage.stride,
            stage.patch / 2,
            1,
        )?;
        let output_norm = norm(&mut roles, &original_name((layout.norm)(i)), width)?;
        let mut blocks = Vec::with_capacity(stage.depth);
        for j in 0..stage.depth {
            let root = original_name((layout.block)(i, j));
            let role = |suffix| format!("{root}.{suffix}");
            let adaptive = matches!(stage.reduction, Reduction::Adaptive);
            let kernel = match stage.reduction {
                Reduction::Full => None,
                Reduction::Strided(ratio) => Some(ratio),
                Reduction::Adaptive => Some(1),
            };
            let reduction = kernel
                .map(|kernel| {
                    Ok::<_, anyhow::Error>(SpatialReduction {
                        projection: spatial_projection(
                            &mut roles,
                            &role(layout.reduction[0]),
                            [width, width, kernel, kernel],
                            kernel,
                            0,
                            1,
                        )?,
                        norm: norm(&mut roles, &role(layout.reduction[1]), width)?,
                        adaptive: adaptive.then_some(AdaptiveSpatialReduction {
                            output: [7, 7],
                            activation: Activation::GeluErf,
                        }),
                    })
                })
                .transpose()?;
            let projected = stage.attention_width;
            let inner = stage.inner;
            let [query, key, value, output] = layout.attention;
            blocks.push(SpatialBlock {
                attention_norm: norm(&mut roles, &role(layout.block_norms[0]), width)?,
                attention: SpatialAttention {
                    heads: stage.heads,
                    query: roles.linear(&role(query), projected, width, geometry.qkv_bias)?,
                    key: roles.linear(&role(key), projected, width, geometry.qkv_bias)?,
                    value: roles.linear(&role(value), projected, width, geometry.qkv_bias)?,
                    output: roles.linear(&role(output), width, projected, true)?,
                    reduction,
                },
                mlp_norm: norm(&mut roles, &role(layout.block_norms[1]), width)?,
                mlp: SpatialMlp {
                    expand: roles.linear(&role(layout.mlp[0]), inner, width, true)?,
                    before_depthwise: adaptive.then_some(Activation::Relu),
                    depthwise: spatial_projection(
                        &mut roles,
                        &format!("{root}.mlp.dwconv.dwconv"),
                        [inner, 1, 3, 3],
                        1,
                        1,
                        inner,
                    )?,
                    activation: geometry.activation,
                    contract: roles.linear(&role(layout.mlp[1]), width, inner, true)?,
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
    let output = match geometry.output {
        SourceOutput::Classification(labels) => {
            SpatialVisionOutput::Classifier(roles.linear("classifier", labels, channels, true)?)
        }
        SourceOutput::Features {
            classifier_labels,
            layout,
        } => {
            if let Some(labels) = classifier_labels {
                let classifier = roles.linear("classifier", labels, channels, true)?;
                roles.bindings.remove(&classifier.weight);
                if let Some(bias) = classifier.bias {
                    roles.bindings.remove(&bias);
                }
            }
            SpatialVisionOutput::Features(layout)
        }
        SourceOutput::Segmentation {
            labels,
            decoder_width,
        } => SpatialVisionOutput::Segmentation(segmentation::bind(
            &mut roles,
            geometry.stages.iter().map(|stage| stage.width),
            decoder_width,
            labels,
        )?),
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {family} tensor {name:?}; restore the original weights for the selected checkpoint namespace and geometry"
        );
    }
    Ok(SpatialReductionVision {
        pixel_channels: geometry.pixel_channels,
        stages,
        output,
        epsilon: geometry.epsilon,
        tensors: roles.bindings,
    })
}
