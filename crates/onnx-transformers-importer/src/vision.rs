pub(crate) mod clip_vision;
pub(crate) mod cohere_compass;
pub(crate) mod convnext;
pub(crate) mod dinov2;
pub(crate) mod dinov3_convnext;
pub(crate) mod dinov3_vit;
pub(crate) mod efficientnet;
pub(crate) mod exaone45;
mod fused_frame_block;
pub(crate) mod gemma4;
pub(crate) mod glm_axial_vision;
pub(crate) mod internvl_vision;
pub(crate) mod levit;
pub(crate) mod lfm3_vision;
pub(crate) mod lightglue_assignment;
pub(crate) mod llava_onevision15;
pub(crate) mod mgp_str;
pub(crate) mod mobilenet;
pub(crate) mod mobilenet_v1;
pub(crate) mod mobilevit;
pub(crate) mod ovis25;
pub(crate) mod poolformer;
pub(crate) mod qianfan_projector;
pub(crate) mod qianfan_stem;
pub(crate) mod qianfan_text;
pub(crate) mod qwen2_vl_tower;
pub(crate) mod qwen4_vision;
pub(crate) mod regnet;
pub(crate) mod relative_bias;
pub(crate) mod resnet;
pub(crate) mod sam3;
pub(crate) mod siglip2_vision;
pub(crate) mod siglip_vision;
pub(crate) mod spatial_reduction;
pub(crate) mod step3p7_embeddings;
pub(crate) mod step3p7_projector;
pub(crate) mod step3p7_stem;
pub(crate) mod superpoint;
pub(crate) mod swiftformer;
pub(crate) mod swin;
pub(crate) mod uvdoc;
pub(crate) mod vit;
pub(crate) mod vitpose;

use crate::{
    CONFIG, INDEX, ImportOptions, ShardIndex, config::label_rows, open_checkpoint_weights,
    read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::builder::Limits;
use nxrt_mobius::models::{
    clip::{self, ClipDefinition, ClipModel, NormKind, NormWeights, VisionTask},
    conv_norm::{ConvActivation, ConvBatchNorm, ConvPadding},
    convnext::ConvNext,
    mobilenet::MobileNet,
    poolformer::PoolFormer,
    resnet::ResNet,
    spatial_conv::SpatialProjection,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

fn merge_coordinates(h: usize, w: usize, merge: usize) -> impl Iterator<Item = [usize; 2]> {
    (0..h).step_by(merge).flat_map(move |y| {
        (0..w).step_by(merge).flat_map(move |x| {
            (0..merge).flat_map(move |dy| (0..merge).map(move |dx| [y + dy, x + dx]))
        })
    })
}

pub(super) fn open_component_weights(
    directory: &Path,
    namespace: &str,
    keys: &[&str],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    if directory
        .join(INDEX)
        .try_exists()
        .with_context(|| format!("inspect checkpoint index for tensors under {namespace}"))?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .with_context(|| format!("read SafeTensors index for tensors under {namespace}"))?;
        ensure!(
            index
                .weight_map
                .keys()
                .filter(|k| k.starts_with(namespace))
                .all(|k| keys.contains(&k.as_str())),
            "unexpected checkpoint tensor under {namespace}; restore the original component tensors"
        );
        index.open_selected(directory, keys.iter().copied(), admission)
    } else {
        open_checkpoint_weights(directory, admission)
    }
}

pub(crate) enum VisionDefinition {
    Transformer(Box<ClipDefinition>),
    Residual(Box<ResNet>),
    ConvNext(Box<ConvNext>),
    MobileNet(Box<MobileNet>),
    PoolFormer(Box<PoolFormer>),
    FamilyBuilder(Box<BuildFamilyVision>),
}

type BuildFamilyVision = dyn FnOnce(Limits) -> Result<(VisionGeometry, Graph)>;

impl VisionDefinition {
    fn from_builder(
        build: impl FnOnce(Limits) -> Result<(VisionGeometry, Graph)> + 'static,
    ) -> Self {
        Self::FamilyBuilder(Box::new(build))
    }
}

pub(crate) type PreparedVision = Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<VisionDefinition>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisionKind {
    Classification,
    Features,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Size {
    Scalar(usize),
    Pair([usize; 2]),
}

impl Size {
    fn square(&self, model: &str, field: &str) -> Result<usize> {
        let n = match *self {
            Self::Scalar(n) => n,
            Self::Pair([h, w]) => {
                ensure!(
                    h == w,
                    "{model} {field}={h}x{w} is not square; supply the original square RGB profile"
                );
                h
            }
        };
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "{model} {field}={n} must be positive and fit ONNX Int64; restore the original size"
        );
        Ok(n)
    }
}

pub(super) fn square_patch_grid(
    model: &str,
    image_size: &Size,
    patch_size: &Size,
    channels: Option<usize>,
    positioned_prefix: usize,
) -> Result<(usize, usize, usize)> {
    let image = image_size.square(model, "image_size")?;
    let patch = patch_size.square(model, "patch_size")?;
    ensure!(
        channels.unwrap_or(3) == 3 && image.is_multiple_of(patch),
        "{model} requires a square three-channel image divisible by the patch size; got image {image}, patch {patch}, channels {channels:?}"
    );
    let positions = (image / patch).checked_pow(2).and_then(|n| n.checked_add(positioned_prefix))
        .filter(|&n| i64::try_from(n).is_ok())
        .with_context(|| format!("{model} patch grid and positioned prefix exceed ONNX Int64; restore the original image geometry"))?;
    Ok((image, patch, positions))
}

pub(super) fn layer_norm(
    roles: &mut crate::Roles<'_>,
    stem: &str,
    width: usize,
) -> Result<NormWeights> {
    Ok(NormWeights {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: Some(roles.take(&format!("{stem}.bias"), &[width])?),
        kind: NormKind::LayerNorm,
    })
}

pub(super) fn normalized_conv(
    roles: &mut crate::Roles<'_>,
    stem: &str,
    dims: [usize; 4],
    stride: usize,
    groups: usize,
    padding: ConvPadding,
    activation: ConvActivation,
) -> Result<ConvBatchNorm> {
    let weight = roles.take(&format!("{stem}.convolution.weight"), &dims)?;
    let counter = format!("{stem}.normalization.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == nxrt_ir::DataType::Int64 && tensor.shape.is_empty(),
            "training counter {counter:?} must have original scalar Int64 storage; restore the checkpoint buffer"
        );
    }
    let mut norm = Vec::with_capacity(4);
    for role in ["weight", "bias", "running_mean", "running_var"] {
        norm.push(roles.take(&format!("{stem}.normalization.{role}"), &[dims[0]])?);
    }
    Ok(ConvBatchNorm {
        weight,
        norm: norm.try_into().expect("four declared BatchNorm roles"),
        stride,
        groups,
        padding,
        activation,
    })
}

pub(super) fn spatial_projection(
    roles: &mut crate::Roles<'_>,
    stem: &str,
    shape: [usize; 4],
    stride: usize,
    padding: usize,
    groups: usize,
) -> Result<SpatialProjection> {
    Ok(SpatialProjection {
        weight: roles.take(&format!("{stem}.weight"), &shape)?,
        bias: roles.take(&format!("{stem}.bias"), &[shape[0]])?,
        stride,
        padding,
        groups,
    })
}

/// A batch-one image classifier with Float32 `pixel_values` and raw `logits`.
pub struct ImportedImageClassifier {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// Fixed `(width, height)` if required by the model; otherwise both axes are symbolic.
    pub pixel_dimensions: Option<(usize, usize)>,
    pub num_labels: usize,
}

pub struct ImportedSegformerSegmentation {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub num_labels: usize,
}

/// Import SegFormer semantic segmentation. Supply batch-one Float32 NCHW
/// `pixel_values`. `logits` is Float32 `[1, labels, first_stage_height,
/// first_stage_width]`, before caller-side resize or label decoding.
pub fn import_segformer_segmentation_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSegformerSegmentation> {
    let bytes = vision_config(directory, options)?;
    let define = spatial_reduction::prepare_segformer_segmentation(&bytes)?;
    let (built, graph, weights) = build_vision(directory, admission, options, define)?;
    Ok(ImportedSegformerSegmentation {
        graph,
        weights,
        num_labels: built.projected_width,
    })
}

pub struct ImportedBeitMaskedImage {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub pixel_dimensions: (usize, usize),
    pub patch_count: usize,
    pub vocabulary_size: usize,
}

/// Import visual-token prediction from `BeitForMaskedImageModeling`.
/// Supply batch-one Float32 NCHW `pixel_values` and Bool `bool_masked_pos`
/// `[1, patches]`. `logits` has shape `[1, patches, vocabulary_size]` and
/// includes both masked and visible patches, without the CLS row.
pub fn import_beit_masked_image_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedBeitMaskedImage> {
    let bytes = vision_config(directory, options)?;
    let define = relative_bias::prepare_masked_beit(&bytes)?;
    let (built, graph, weights) = build_vision(directory, admission, options, define)?;
    Ok(ImportedBeitMaskedImage {
        graph,
        weights,
        pixel_dimensions: built
            .pixel_dimensions
            .context("BEiT masked image graph must have a fixed pixel grid")?,
        patch_count: built
            .tokens
            .and_then(TokenCount::fixed)
            .context("BEiT masked image graph must declare its patch count")?,
        vocabulary_size: built.projected_width,
    })
}

/// A batch-one image encoder with Float32 `pixel_values` and final `hidden_states`.
pub struct ImportedImageFeatures {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub pixel_dimensions: Option<(usize, usize)>,
    pub layout: ImageFeatureLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFeatureLayout {
    /// `[1, sequence, features]`, including any special tokens before patches.
    Tokens {
        sequence_length: usize,
        hidden_size: usize,
    },
    /// `[1, sequence, features]` with sequence length derived from the image.
    DynamicTokens { hidden_size: usize },
    /// `[1, channels, height, width]` before any pooling or classifier.
    Nchw { channels: usize },
}

/// Import an image classification graph from a local data-only Transformers checkpoint.
/// The caller supplies already resized and normalized CHW pixels as a batch of one.
pub fn import_image_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedImageClassifier> {
    let (built, graph, weights) =
        import_vision(directory, admission, options, VisionKind::Classification)?;
    Ok(ImportedImageClassifier {
        graph,
        weights,
        pixel_dimensions: built.pixel_dimensions,
        num_labels: built.projected_width,
    })
}

/// Import an image encoder from a local checkpoint. The caller supplies already
/// resized and normalized CHW pixels as a batch of one.
pub fn import_image_feature_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedImageFeatures> {
    let (built, graph, weights) =
        import_vision(directory, admission, options, VisionKind::Features)?;
    Ok(ImportedImageFeatures {
        graph,
        weights,
        pixel_dimensions: built.pixel_dimensions,
        layout: match built.tokens {
            None => ImageFeatureLayout::Nchw {
                channels: built.projected_width,
            },
            Some(TokenCount::Fixed(sequence_length)) => ImageFeatureLayout::Tokens {
                sequence_length,
                hidden_size: built.projected_width,
            },
            Some(TokenCount::Dynamic) => ImageFeatureLayout::DynamicTokens {
                hidden_size: built.projected_width,
            },
        },
    })
}

pub(crate) struct VisionGeometry {
    pixel_dimensions: Option<(usize, usize)>,
    tokens: Option<TokenCount>,
    projected_width: usize,
}

enum TokenCount {
    Fixed(usize),
    Dynamic,
}

impl TokenCount {
    fn fixed(self) -> Option<usize> {
        match self {
            Self::Fixed(n) => Some(n),
            Self::Dynamic => None,
        }
    }
}

impl VisionGeometry {
    fn projected(
        graph: Graph,
        pixel_dimensions: (usize, usize),
        tokens: Option<usize>,
        projected_width: usize,
    ) -> (Self, Graph) {
        (
            Self {
                pixel_dimensions: Some(pixel_dimensions),
                tokens: tokens.map(TokenCount::Fixed),
                projected_width,
            },
            graph,
        )
    }

    fn spatial((graph, channels): (Graph, usize)) -> (Self, Graph) {
        (
            Self {
                pixel_dimensions: None,
                tokens: None,
                projected_width: channels,
            },
            graph,
        )
    }

    fn dynamic_tokens((graph, hidden_size): (Graph, usize)) -> (Self, Graph) {
        (
            Self {
                pixel_dimensions: None,
                tokens: Some(TokenCount::Dynamic),
                projected_width: hidden_size,
            },
            graph,
        )
    }
}

fn import_vision(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    kind: VisionKind,
) -> Result<(VisionGeometry, Graph, Arc<WeightStore>)> {
    let bytes = vision_config(directory, options)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let prepare = registry::vision_prepare(&identity.model_type).with_context(|| {
        format!(        "model_type {:?} is not a supported vision model; supply a documented vision checkpoint", identity.model_type)
    })?;
    let define = prepare(&bytes, kind)?;
    build_vision(directory, admission, options, define)
}

fn vision_config(directory: &Path, options: ImportOptions) -> Result<Vec<u8>> {
    ensure!(
        options.context_limit.is_none(),
        "image import does not take a text context_limit; omit that option"
    );
    read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)
}

fn numbered_backbone_stages(count: usize) -> Vec<String> {
    std::iter::once(String::from("stem"))
        .chain((1..count).map(|i| format!("stage{i}")))
        .collect()
}

fn select_backbone_stages(
    model: &str,
    names: &[String],
    features: Option<&[String]>,
    indices: Option<&[i64]>,
) -> Result<Vec<usize>> {
    let count = names.len();
    ensure!(
        count > 0,
        "{model} backbone has no configured feature stages"
    );
    let by_name = features
        .map(|features| {
            features
                .iter()
                .map(|name| {
                    names.iter().position(|n| n == name).with_context(|| {
                        format!(
                            "unknown {model} feature stage {name:?}; use the configured stage names"
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let by_index = indices
        .map(|indices| {
            indices
                .iter()
                .map(|&index| {
                    let normalized = if index < 0 {
                        index + count as i64
                    } else {
                        index
                    };
                    usize::try_from(normalized)
                        .ok()
                        .filter(|&i| i < count)
                        .with_context(|| {
                            format!(
                                "{model} feature index {index} is outside {count} configured stages"
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    ensure!(
        by_name
            .as_ref()
            .zip(by_index.as_ref())
            .is_none_or(|(a, b)| a == b),
        "{model} out_features and out_indices must select the same feature stages"
    );
    let stages = by_name.or(by_index).unwrap_or_else(|| vec![count - 1]);
    ensure!(
        !stages.is_empty() && stages.windows(2).all(|pair| pair[0] < pair[1]),
        "{model} feature stages must be nonempty, strictly increasing and unique"
    );
    Ok(stages)
}

fn build_vision(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    define: PreparedVision,
) -> Result<(VisionGeometry, Graph, Arc<WeightStore>)> {
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let definition = define(&source)?;
    let (geometry, graph) = match definition {
        VisionDefinition::Transformer(definition) => {
            let resolved = clip::resolve(*definition, 512, 16_384)
                .context("resolve vision geometry and original weight roles")?;
            let model = ClipModel::new(resolved)?;
            let built = VisionTask::default().build(&model, options.graph_limits)?;
            let (graph, _) = built.artifact.into_parts();
            (
                VisionGeometry {
                    pixel_dimensions: Some(built.pixel_dimensions),
                    tokens: Some(TokenCount::Fixed(built.patch_rows)),
                    projected_width: built.projected_width,
                },
                graph,
            )
        }
        VisionDefinition::Residual(definition) => {
            VisionGeometry::spatial(definition.build(options.graph_limits)?)
        }
        VisionDefinition::ConvNext(definition) => {
            VisionGeometry::spatial(definition.build(options.graph_limits)?)
        }
        VisionDefinition::MobileNet(definition) => {
            VisionGeometry::spatial(definition.build(options.graph_limits)?)
        }
        VisionDefinition::PoolFormer(definition) => {
            VisionGeometry::spatial(definition.build(options.graph_limits)?)
        }
        VisionDefinition::FamilyBuilder(build) => build(options.graph_limits)?,
    };
    let (graph, weights) = crate::bind_component(
        "vision",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((geometry, graph.into_parts().0, weights))
}
