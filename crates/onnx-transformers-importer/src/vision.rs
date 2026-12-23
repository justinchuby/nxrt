pub(crate) mod beit;
pub(crate) mod clip_classifier;
pub(crate) mod convnext;
pub(crate) mod dinov2;
pub(crate) mod dinov3_vit;
pub(crate) mod efficientnet;
pub(crate) mod levit;
pub(crate) mod mobilenet;
pub(crate) mod mobilevit;
pub(crate) mod poolformer;
pub(crate) mod qwen2_vl_tower;
pub(crate) mod regnet;
pub(crate) mod resnet;
pub(crate) mod segformer;
pub(crate) mod siglip_classifier;
pub(crate) mod swin;
pub(crate) mod vit;

use crate::{
    CONFIG, ImportOptions, open_checkpoint_weights, read_checkpoint_metadata, registry, resolver,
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
use std::{collections::BTreeMap, path::Path, sync::Arc};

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

pub(super) fn label_rows(
    model: &str,
    declared: Option<usize>,
    id2label: Option<&BTreeMap<usize, String>>,
    label2id: Option<&BTreeMap<String, usize>>,
) -> Result<usize> {
    let labels = declared
        .or_else(|| id2label.map(BTreeMap::len))
        .unwrap_or(2);
    ensure!(
        labels > 0
            && i64::try_from(labels).is_ok()
            && id2label.is_none_or(|map| map.keys().copied().eq(0..labels))
            && label2id.is_none_or(|map| map.iter().all(|(name, &id)| {
                id < labels && id2label.is_none_or(|reverse| reverse.get(&id) == Some(name))
            })),
        "{model} label metadata must describe {labels} positive contiguous classifier rows; restore the original label indices"
    );
    Ok(labels)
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
        layout: built.tokens.map_or(
            ImageFeatureLayout::Nchw {
                channels: built.projected_width,
            },
            |sequence_length| ImageFeatureLayout::Tokens {
                sequence_length,
                hidden_size: built.projected_width,
            },
        ),
    })
}

pub(crate) struct VisionGeometry {
    pixel_dimensions: Option<(usize, usize)>,
    tokens: Option<usize>,
    projected_width: usize,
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
                tokens,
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
}

fn import_vision(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    kind: VisionKind,
) -> Result<(VisionGeometry, Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "image import does not take a text context_limit; omit that option"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let prepare = registry::vision_prepare(&identity.model_type).with_context(|| {
        format!(        "model_type {:?} is not a supported vision model; supply a documented vision checkpoint", identity.model_type)
    })?;
    let define = prepare(&bytes, kind)?;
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
                    tokens: Some(built.patch_rows),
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
