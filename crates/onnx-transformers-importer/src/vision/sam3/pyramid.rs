use super::{Config, tower::TowerConfig};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    spatial_feature_pyramid::{self, PyramidConvolution, PyramidLevel, PyramidScale},
    tiled_patch_transformer::TiledPatchTransformer,
};
use serde::Deserialize;
use serde_json::Value;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Profile {
    backbone_config: Option<Value>,
    fpn_hidden_size: Option<usize>,
    scale_factors: Option<Vec<f32>>,
}

pub struct ImportedSam3Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
}

/// Import the Float32 SAM3 ViT and feature pyramid from a standalone vision,
/// image, or tracker checkpoint. This does not run detection or tracking.
pub fn import_sam3_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3Vision> {
    let bytes = vision_config(directory, options)?;
    let config = PyramidConfig::read(&bytes)?;
    import_pyramid(directory, admission, options, config, "sam3_vision")
}

/// Import the video parent's detector backbone and detector neck. Use the
/// retained pyramid levels as inputs to the prepared image detector head.
/// The separate tracker neck is not bound by this graph.
pub fn import_sam3_video_detector_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3Vision> {
    let bytes = vision_config(directory, options)?;
    let detector = super::image_head::parent_detector_config(&bytes)?;
    let config = PyramidConfig::read_parent_detector(&detector)?;
    import_pyramid(
        directory,
        admission,
        options,
        config,
        "sam3_video_detector_vision",
    )
}

fn import_pyramid(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    config: PyramidConfig,
    graph_name: &str,
) -> Result<ImportedSam3Vision> {
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let pyramid = config.bind(&source)?;
    let graph = spatial_feature_pyramid::build(
        &pyramid.tower,
        &pyramid.levels,
        pyramid.width,
        options.graph_limits,
    )
    .context("build the SAM3 vision feature pyramid")?;
    let (artifact, weights) = bind_component(
        graph_name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3Vision {
        graph: artifact.into_parts().0,
        weights,
        image_shape: pyramid.tower.stem.image,
    })
}

/// Import normalized NCHW `pixel_values` into raw skip maps, coarse NCHW
/// `image_embeddings`, and raster-major `vision_features` and `vision_positions`.
/// Skip projections and the initial no-memory addition are applied by
/// the downstream mask decoder, not this graph.
pub fn import_sam3_tracker_video_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3Vision> {
    let bytes = vision_config(directory, options)?;
    let config = PyramidConfig::read(&bytes)?;
    ensure!(
        matches!(
            config.route,
            VisionRoute::TrackerVideo | VisionRoute::VideoParent
        ),
        "video tracking features require a built-in Sam3TrackerVideoModel or Sam3VideoModel checkpoint"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let pyramid = config.bind(&source)?;
    let levels = match pyramid.levels.as_slice() {
        levels @ [_, _, _, _] => &levels[..3],
        _ => anyhow::bail!(
            "SAM3 Tracker Video requires four pyramid scales before dropping the final level"
        ),
    };
    let graph = spatial_feature_pyramid::build_tracking_features(
        &pyramid.tower,
        levels,
        pyramid.width,
        options.graph_limits,
    )
    .context("build SAM3 Tracker Video pixel features")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_video_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3Vision {
        graph: artifact.into_parts().0,
        weights,
        image_shape: pyramid.tower.stem.image,
    })
}

pub(super) struct VisionPyramid {
    pub tower: TiledPatchTransformer,
    pub levels: Vec<PyramidLevel>,
    pub width: usize,
}

impl VisionPyramid {
    pub(super) fn tracker_levels(&self) -> Result<&[PyramidLevel; 3]> {
        self.levels.as_slice().try_into()
            .context("tracker pixel decoding requires exactly three pyramid levels ordered 4x, 2x, then 1x relative to the prompt grid")
    }
}

pub(super) struct PyramidConfig {
    profile: Profile,
    stem: Config,
    tower: TowerConfig,
    route: VisionRoute,
}

impl PyramidConfig {
    pub(super) fn image_shape(&self) -> [usize; 3] {
        self.stem.image_shape()
    }

    pub(super) fn read_parent_detector(bytes: &[u8]) -> Result<Self> {
        let mut config = Self::read(bytes)?;
        ensure!(
            matches!(config.route, VisionRoute::Image),
            "SAM3 Video detector requires an image detector vision configuration"
        );
        config.route = VisionRoute::VideoDetector;
        Ok(config)
    }

    pub(super) fn read(bytes: &[u8]) -> Result<Self> {
        let root: Value =
            serde_json::from_slice(bytes).context("read SAM3 vision checkpoint config")?;
        let video_side = root
            .get("image_size")
            .cloned()
            .unwrap_or_else(|| serde_json::json!(1008));
        let (config, route) = match root["model_type"].as_str() {
            Some("sam3_vision_model") => (root, VisionRoute::Standalone),
            Some("sam3") => {
                check_config(&root, "sam3", "Sam3Model")?;
                (nested(&root, "vision_config"), VisionRoute::Image)
            }
            Some("sam3_lite_text") => {
                check_config(&root, "sam3_lite_text", "Sam3LiteTextModel")?;
                (nested(&root, "vision_config"), VisionRoute::Image)
            }
            Some("sam3_tracker") => {
                check_config(&root, "sam3_tracker", "Sam3TrackerModel")?;
                (nested(&root, "vision_config"), VisionRoute::Tracker)
            }
            Some("sam3_tracker_video") => {
                check_config(&root, "sam3_tracker_video", "Sam3TrackerVideoModel")?;
                (nested(&root, "vision_config"), VisionRoute::TrackerVideo)
            }
            Some("sam3_video") => {
                check_config(&root, "sam3_video", "Sam3VideoModel")?;
                let detector = nested(&root, "detector_config");
                check_config(&detector, "sam3", "Sam3Model")?;
                let tracker = nested(&root, "tracker_config");
                check_config(&tracker, "sam3_tracker_video", "Sam3TrackerVideoModel")?;
                (nested(&detector, "vision_config"), VisionRoute::VideoParent)
            }
            other => anyhow::bail!(
                "model_type={other:?} does not provide a supported SAM3 vision pyramid; use a built-in SAM3 vision, image, or tracker checkpoint"
            ),
        };
        check_config(&config, "sam3_vision_model", "Sam3VisionModel")?;
        let mut profile: Profile =
            serde_json::from_value(config).context("read SAM3 vision pyramid geometry")?;
        let mut backbone = profile
            .backbone_config
            .take()
            .unwrap_or_else(|| serde_json::json!({}));
        check_config(&backbone, "sam3_vit_model", "Sam3ViTModel")?;
        if matches!(route, VisionRoute::TrackerVideo) {
            backbone["image_size"] = video_side;
        }
        let stem: Config =
            serde_json::from_value(backbone.clone()).context("read SAM3 ViT patch geometry")?;
        let tower: TowerConfig =
            serde_json::from_value(backbone).context("read SAM3 ViT attention geometry")?;
        Ok(Self {
            profile,
            stem,
            tower,
            route,
        })
    }

    pub(super) fn bind(self, source: &AdmittedSafeTensors) -> Result<VisionPyramid> {
        let Self {
            profile,
            stem: config,
            tower: c,
            route,
        } = self;
        let [backbone, neck] = route.namespaces(source)?;
        let tower = c.bind(&config, source, backbone)?;
        let width = profile.fpn_hidden_size.unwrap_or(256);
        ensure!(
            width > 0 && width.is_multiple_of(4),
            "SAM3 vision fpn_hidden_size={width} must be positive and divisible by four"
        );
        let hidden = config.hidden_size.map_or(1024, std::num::NonZeroUsize::get);
        let scales = profile
            .scale_factors
            .unwrap_or_else(|| vec![4., 2., 1., 0.5]);
        ensure!(
            !scales.is_empty(),
            "SAM3 vision scale_factors must include at least one pyramid scale"
        );
        let mut roles = Roles::in_namespace(
            source,
            neck,
            "fpn_layers.0.proj1.weight",
            Some(DataType::Float32),
        )?;
        let levels = scales.into_iter().enumerate().map(|(i, scale)| {
        let stem = format!("fpn_layers.{i}");
        let (scale, intermediate) = match scale {
            0.5 => (PyramidScale::Half, hidden),
            1. => (PyramidScale::Identity, hidden),
            2. | 4. => {
                ensure!(hidden >= scale as usize, "SAM3 vision scale {scale} requires hidden_size at least {scale}; got {hidden}");
                let first = convolution(&mut roles, &format!("{stem}.scale_layers.0"), [hidden, hidden / 2, 2, 2], hidden / 2)?;
                if scale == 2. {
                    (PyramidScale::Double(first), hidden / 2)
                } else {
                    let second = convolution(&mut roles, &format!("{stem}.scale_layers.2"), [hidden / 2, hidden / 4, 2, 2], hidden / 4)?;
                    (PyramidScale::Quadruple(Box::new([first, second])), hidden / 4)
                }
            }
            other => anyhow::bail!("SAM3 vision scale_factors[{i}]={other} is unsupported; use 0.5, 1, 2, or 4"),
        };
        Ok(PyramidLevel {
            scale,
            projection: [
                convolution(&mut roles, &format!("{stem}.proj1"), [width, intermediate, 1, 1], width)?,
                convolution(&mut roles, &format!("{stem}.proj2"), [width, width, 3, 3], width)?,
            ],
        })
    }).collect::<Result<Vec<_>>>()?;
        if let Some(role) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected SAM3 vision tensor {neck}{role}; restore the weights matching the pyramid configuration"
            );
        }
        Ok(VisionPyramid {
            tower,
            levels,
            width,
        })
    }
}

#[derive(Clone, Copy)]
enum VisionRoute {
    Standalone,
    Image,
    Tracker,
    TrackerVideo,
    VideoParent,
    VideoDetector,
}

impl VisionRoute {
    fn namespaces(self, source: &AdmittedSafeTensors) -> Result<[&'static str; 2]> {
        const IMAGE: [&str; 2] = ["vision_encoder.backbone.", "vision_encoder.neck."];
        const LEGACY_TRACKER: [&str; 2] = [
            "tracker_model.detector_model.vision_encoder.backbone.",
            "tracker_model.tracker_neck.",
        ];
        match self {
            Self::Standalone => Ok(["backbone.", "neck."]),
            Self::Image => Ok(IMAGE),
            Self::VideoParent => Ok(["detector_model.vision_encoder.backbone.", "tracker_neck."]),
            Self::VideoDetector => Ok([
                "detector_model.vision_encoder.backbone.",
                "detector_model.vision_encoder.neck.",
            ]),
            Self::Tracker | Self::TrackerVideo => {
                let wrapped = if matches!(self, Self::TrackerVideo) {
                    [
                        "tracker_model.vision_encoder.backbone.",
                        "tracker_model.vision_encoder.neck.",
                    ]
                } else {
                    LEGACY_TRACKER
                };
                let mut present = [false; 4];
                for (key, _) in source.tensors() {
                    for (seen, prefix) in present.iter_mut().zip(IMAGE.into_iter().chain(wrapped)) {
                        *seen |= key.starts_with(prefix);
                    }
                }
                match present {
                    [true, true, false, false] => Ok(IMAGE),
                    [false, false, true, true] => Ok(wrapped),
                    _ => anyhow::bail!(
                        "SAM3 tracker vision requires one complete weight layout (canonical backbone/neck and legacy backbone/neck presence: {present:?}); restore a matching pair of original tower and neck namespaces without mixing layouts"
                    ),
                }
            }
        }
    }
}

fn nested(config: &Value, name: &str) -> Value {
    config
        .get(name)
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}))
}

pub(super) fn check_config(config: &Value, model_type: &str, architecture: &str) -> Result<()> {
    ensure!(
        config.is_object()
            && config["auto_map"].is_null()
            && (config["model_type"].is_null()
                || config["model_type"].as_str() == Some(model_type))
            && (config["architectures"].is_null()
                || config["architectures"].as_array().is_some_and(
                    |a| matches!(a.as_slice(), [name] if name.as_str() == Some(architecture))
                )),
        "SAM3 vision requires a built-in {architecture} configuration (model_type={model_type}) without custom code"
    );
    let read_dtype = |key| -> Result<Option<&str>> {
        let value = &config[key];
        if value.is_null() {
            return Ok(None);
        }
        Ok(Some(value.as_str().with_context(|| {
            format!("SAM3 {architecture} {key} must be a dtype string")
        })?))
    };
    let dtype = declared_dtype(read_dtype("dtype")?, read_dtype("torch_dtype")?)?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "SAM3 vision does not support {dtype:?}; supply original Float32 weights"
    );
    Ok(())
}

fn convolution(
    roles: &mut Roles<'_>,
    name: &str,
    shape: [usize; 4],
    out: usize,
) -> Result<PyramidConvolution> {
    Ok(PyramidConvolution {
        weight: roles.take_parameter(&format!("{name}.weight"), &shape)?,
        bias: roles.take_parameter(&format!("{name}.bias"), &[out])?,
    })
}
