use super::{
    geometry::{linear, norm},
    pyramid::{PyramidConfig, VisionPyramid},
    tracker_mask_override::{ImportedSam3TrackerMaskOverride, bind_mask_override},
    tracker_memory::tracker_video_config,
    tracker_pointers::bind_pointer_projection,
    tracker_prompts::{
        Sam3TrackerSparsePrompts, bind_image_fourier, read_prompt_config, read_prompt_config_for,
    },
};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    sparse_prompt_mask_pipeline::{self, MaskPrompts},
    spatial_prompt_encoder::PromptAttention,
    two_way_mask_decoder::{MaskSelection, TwoWayMaskDecoder},
    two_way_spatial_attention::{
        SpatialFeedForward, TwoWayGuidance, TwoWaySpatialAttention, TwoWaySpatialLayer,
    },
};
use nxrt_mobius::{builder::Parameter, nn::LayerNorm};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    mask_decoder_config: Option<Decoder>,
}

#[derive(Clone, Copy)]
enum PreparedFrame {
    Image,
    Video,
    InitialVideo,
}

#[derive(Default, Deserialize)]
struct Decoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<NonZeroUsize>,
    mlp_dim: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    attention_downsample_rate: Option<NonZeroUsize>,
    num_multimask_outputs: Option<NonZeroUsize>,
    iou_head_hidden_dim: Option<NonZeroUsize>,
    iou_head_depth: Option<NonZeroUsize>,
    dynamic_multimask_via_stability: Option<bool>,
    dynamic_multimask_stability_delta: Option<f32>,
    dynamic_multimask_stability_thresh: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3TrackerTwoWay {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

pub struct ImportedSam3TrackerMaskDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
    pub mask_candidates: usize,
}

/// Decode all tracker mask candidates from prepared image and prompt embeddings.
/// Pass the finer 4x and 2x feature maps as `high_res_features.0` and `.1`.
/// This graph returns raw mask logits, IoU scores, mask tokens, and object
/// score logits. It does not select a mask or advance temporal memory.
pub fn import_sam3_tracker_mask_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_masks(
        directory,
        admission,
        options,
        None,
        TwoWayGuidance::default(),
    )
}

/// Import selected tracker masks using the checkpoint's single-mask
/// stability policy or its multimask alternatives. Single-mask fallback
/// changes the mask and IoU but retains the primary mask token.
pub fn import_sam3_tracker_selected_masks_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_sam3_tracker_guided_masks_checkpoint(
        directory,
        admission,
        multimask_output,
        TwoWayGuidance::default(),
        options,
    )
}

/// Decode selected masks from prepared embeddings with optional target guidance.
/// Guidance uses flattened `batch * prompt_sets` in image-major order, and
/// token axes include learned output tokens before the sparse prompt rows.
/// Similarity uses raster `height * width` image rows on its last axis.
pub fn import_sam3_tracker_guided_masks_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    multimask_output: bool,
    guidance: TwoWayGuidance,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_masks(
        directory,
        admission,
        options,
        Some(multimask_output),
        guidance,
    )
}

fn import_masks(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    multimask_output: Option<bool>,
    guidance: TwoWayGuidance,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    let bytes = vision_config(directory, options)?;
    let config = read_config(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (component, selection, mask_candidates) = config.bind_masks(&source, multimask_output)?;
    let graph = component
        .build_with_guidance(selection, guidance, options.graph_limits)
        .context("build the SAM3 tracker mask candidate decoder")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_mask_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskDecoder {
        graph: artifact.into_parts().0,
        weights,
        width: component.transformer.width.get(),
        mask_candidates,
    })
}

/// Decode masks from prepared tracker image maps and pixel-space point or
/// box prompts, with no dense mask input. `image_embeddings` must already
/// include the no-memory addition when using first-frame image features.
pub fn import_sam3_tracker_sparse_mask_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Sam3TrackerSparsePrompts,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_sparse_masks(
        directory,
        admission,
        Some(mode),
        multimask_output,
        options,
        PreparedFrame::Image,
    )
}

/// Decode Tracker Video masks from prepared image maps, where the low-resolution
/// map already includes memory conditioning.
/// Pass `None` for propagation without new prompts, or select points or boxes.
/// Supply raw high-resolution skip maps, before the decoder's skip projections.
/// Outputs are selected raw logits, IoUs, mask tokens, and object scores.
pub fn import_sam3_tracker_video_masks_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_sparse_masks(
        directory,
        admission,
        mode,
        multimask_output,
        options,
        PreparedFrame::Video,
    )
}

/// Decode the first conditioning frame of a Tracker Video checkpoint.
/// Supply the raw coarse image map, raw skip maps, and the chosen sparse
/// prompts. This graph adds the checkpoint's learned no-memory embedding
/// to the coarse map when temporal memory is enabled.
pub fn import_sam3_tracker_video_initial_masks_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Sam3TrackerSparsePrompts,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_sparse_masks(
        directory,
        admission,
        Some(mode),
        multimask_output,
        options,
        PreparedFrame::InitialVideo,
    )
}

fn import_sparse_masks(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
    frame: PreparedFrame,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    #[derive(Deserialize)]
    struct MemoryConfig {
        num_maskmem: Option<usize>,
    }
    let video = !matches!(frame, PreparedFrame::Image);
    let bytes = if video {
        tracker_video_config(directory, options)?
    } else {
        vision_config(directory, options)?
    };
    let config = read_config_for(&bytes, video)?;
    let prompts = read_prompt_config_for(&bytes, video)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prompts = prompts.bind_sparse(&source)?;
    let image_fourier = bind_image_fourier(&source, prompts.width)?;
    let no_memory = if matches!(frame, PreparedFrame::InitialVideo)
        && serde_json::from_slice::<MemoryConfig>(&bytes)
            .context("read Tracker Video num_maskmem for initial conditioning")?
            .num_maskmem
            != Some(0)
    {
        Some(bind_no_memory(&source, prompts.width)?)
    } else {
        None
    };
    let (decoder, selection, mask_candidates) =
        config.bind_masks(&source, Some(multimask_output))?;
    let graph = sparse_prompt_mask_pipeline::build(
        &prompts,
        mode,
        &image_fourier,
        no_memory.as_ref(),
        &decoder,
        selection,
        options.graph_limits,
    )
    .context("compose SAM3 tracker sparse prompts and mask decoding")?;
    let (artifact, weights) = bind_component(
        match frame {
            PreparedFrame::Video => "sam3_tracker_video_masks",
            PreparedFrame::InitialVideo => "sam3_tracker_video_initial_masks",
            PreparedFrame::Image => "sam3_tracker_sparse_mask",
        },
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskDecoder {
        graph: artifact.into_parts().0,
        weights,
        width: prompts.width,
        mask_candidates,
    })
}

/// Decode selected tracker masks using prepared image maps and a dense
/// Float32 `input_masks` prompt `[batch, 1, height, width]`. Supply `mode`
/// for additional point or box prompts, or `None` for a mask-only call.
/// Input masks resize to the checkpoint's prompt size before encoding.
pub fn import_sam3_tracker_mask_feedback_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_mask_feedback(directory, admission, mode, multimask_output, options, false)
}

/// Refine Tracker Video masks using the prior low-resolution mask logits
/// (`input_masks`, Float32 `[batch, 1, H, W]`) and optional sparse prompts.
/// Feed the current memory-conditioned coarse map and raw high-resolution
/// skips. This is a decoder correction, not an external ground-truth mask
/// override, and does not publish a new frame-bank version.
pub fn import_sam3_tracker_video_mask_feedback_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    import_mask_feedback(directory, admission, mode, multimask_output, options, true)
}

/// Initialize a track from an external binary mask and prepared raw image maps.
/// Returns mask logits and scores from the supplied mask plus its decoded,
/// presence-gated `object_pointer`. This graph does not publish frame state.
pub fn import_sam3_tracker_video_external_mask_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskOverride> {
    let bytes = tracker_video_config(directory, options)?;
    let config = read_config_for(&bytes, true)?;
    let prompt_config = read_prompt_config_for(&bytes, true)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prompts = prompt_config.bind_sparse(&source)?;
    let dense = prompt_config.bind_dense(&source)?;
    let (decoder, _, _) = config.bind_masks(&source, Some(true))?;
    let projection = bind_pointer_projection(&source, prompts.width)?;
    let (side, logits_side, downsample) = bind_mask_override(&bytes, &source)?;
    let graph = sparse_prompt_mask_pipeline::build_external_mask(
        (&prompts, &dense),
        &decoder,
        &projection,
        (side, logits_side, &downsample),
        options.graph_limits,
    )
    .context("compose SAM3 Tracker Video external prediction and pointer")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_video_external_mask",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskOverride {
        graph: artifact.into_parts().0,
        weights,
    })
}

fn import_mask_feedback(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
    video: bool,
) -> Result<ImportedSam3TrackerMaskDecoder> {
    let bytes = if video {
        tracker_video_config(directory, options)?
    } else {
        vision_config(directory, options)?
    };
    let config = read_config_for(&bytes, video)?;
    let prompt_config = read_prompt_config_for(&bytes, video)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prompts = prompt_config.bind_sparse(&source)?;
    let dense = prompt_config.bind_dense(&source)?;
    let (decoder, selection, mask_candidates) =
        config.bind_masks(&source, Some(multimask_output))?;
    let graph = sparse_prompt_mask_pipeline::build_with_mask(
        &prompts,
        mode,
        &dense,
        &decoder,
        selection,
        options.graph_limits,
    )
    .context("compose SAM3 tracker mask feedback and decode selected masks")?;
    let (artifact, weights) = bind_component(
        if video {
            "sam3_tracker_video_mask_feedback"
        } else {
            "sam3_tracker_mask_feedback"
        },
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskDecoder {
        graph: artifact.into_parts().0,
        weights,
        width: prompts.width,
        mask_candidates,
    })
}

pub struct ImportedSam3TrackerImageMasks {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub prompt_image_side: usize,
    pub mask_candidates: usize,
}

/// Import first-frame SAM3 Tracker masks from normalized NCHW `pixel_values`
/// and pixel-space point or box prompts. Prompt coordinates use the tracker
/// prompt encoder's `prompt_image_side`. No input mask or temporal state is used.
pub fn import_sam3_tracker_image_masks_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Sam3TrackerSparsePrompts,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerImageMasks> {
    import_image_masks(
        directory,
        admission,
        ImagePrompts::Sparse(mode),
        multimask_output,
        options,
    )
}

/// Import first-frame tracker masks from normalized NCHW `pixel_values`
/// and a Float32 `input_masks` prompt `[batch, 1, height, width]`.
/// Pass `None` for mask-only inference or select additional point/box prompts
/// in the returned `prompt_image_side` coordinate system. No temporal state is used.
pub fn import_sam3_tracker_image_mask_feedback_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: Option<Sam3TrackerSparsePrompts>,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerImageMasks> {
    import_image_masks(
        directory,
        admission,
        ImagePrompts::Feedback(mode),
        multimask_output,
        options,
    )
}

enum ImagePrompts {
    Sparse(Sam3TrackerSparsePrompts),
    Feedback(Option<Sam3TrackerSparsePrompts>),
}

fn load_image_pyramid(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    bytes: &[u8],
    width: usize,
) -> Result<(AdmittedSafeTensors, VisionPyramid)> {
    #[derive(Deserialize)]
    struct VisionSizes {
        backbone_feature_sizes: Option<Vec<[usize; 2]>>,
    }
    #[derive(Deserialize)]
    struct ImageConfig {
        vision_config: Option<VisionSizes>,
    }
    let vision = PyramidConfig::read(bytes)?;
    let sizes = serde_json::from_slice::<ImageConfig>(bytes)
        .context("read tracker image feature sizes")?
        .vision_config
        .and_then(|c| c.backbone_feature_sizes)
        .unwrap_or_else(|| vec![[288; 2], [144; 2], [72; 2]]);
    let source = open_checkpoint_weights(directory, admission)?;
    let pyramid = vision.bind(&source)?;
    let image_shape = pyramid.tower.stem.image;
    let patch_grid = image_shape[1] / pyramid.tower.stem.patch;
    let actual_sizes = pyramid
        .levels
        .iter()
        .map(|level| Ok([level.output_side(patch_grid)?; 2]))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        sizes == actual_sizes && pyramid.width == width,
        "tracker declares feature sizes {sizes:?}, but its pyramid produces {actual_sizes:?} with width {} (prompt width {}); use a matching checkpoint",
        pyramid.width,
        width
    );
    Ok((source, pyramid))
}

pub struct ImportedSam3TrackerImageFeatures {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// Normalized pixel input in CHW order, excluding the batch axis.
    pub image_shape: [usize; 3],
    /// Point and box coordinate grid, independent of the pixel input size.
    pub prompt_image_side: usize,
}

/// Encode one batch of images once for repeated sparse prompts and mask refinements.
/// Feed all three named outputs unchanged to the prepared-image decoder graphs.
pub fn import_sam3_tracker_image_features_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerImageFeatures> {
    let bytes = vision_config(directory, options)?;
    let prompt = read_prompt_config(&bytes)?;
    let (prompt_image_side, _, side) = prompt.geometry()?;
    let (source, pyramid) =
        load_image_pyramid(directory, admission.clone(), &bytes, prompt.width())?;
    let graph = sparse_prompt_mask_pipeline::build_image_features(
        &pyramid.tower,
        pyramid.tracker_levels()?,
        &bind_no_memory(&source, pyramid.width)?,
        pyramid.width,
        side,
        options.graph_limits,
    )
    .context("prepare reusable SAM3 tracker image features")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_image_features",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerImageFeatures {
        graph: artifact.into_parts().0,
        weights,
        image_shape: pyramid.tower.stem.image,
        prompt_image_side,
    })
}

fn import_image_masks(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mode: ImagePrompts,
    multimask_output: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerImageMasks> {
    let bytes = vision_config(directory, options)?;
    let config = read_config(&bytes)?;
    let prompt_config = read_prompt_config(&bytes)?;
    let (source, pyramid) =
        load_image_pyramid(directory, admission.clone(), &bytes, prompt_config.width())?;
    let image_shape = pyramid.tower.stem.image;
    let prompts = prompt_config.bind_sparse(&source)?;
    let image_fourier;
    let dense;
    let mode = match mode {
        ImagePrompts::Sparse(mode) => {
            image_fourier = bind_image_fourier(&source, prompts.width)?;
            MaskPrompts::Sparse(Some(mode), &image_fourier)
        }
        ImagePrompts::Feedback(mode) => {
            dense = prompt_config.bind_dense(&source)?;
            MaskPrompts::Feedback(mode, &dense)
        }
    };
    let no_memory = bind_no_memory(&source, prompts.width)?;
    let (decoder, selection, mask_candidates) =
        config.bind_masks(&source, Some(multimask_output))?;
    let graph = sparse_prompt_mask_pipeline::build_from_pixels(
        (&pyramid.tower, pyramid.tracker_levels()?),
        &no_memory,
        (&prompts, mode),
        &decoder,
        selection,
        options.graph_limits,
    )
    .context("compose SAM3 tracker first-frame image segmentation")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_image_masks",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerImageMasks {
        graph: artifact.into_parts().0,
        weights,
        image_shape,
        prompt_image_side: prompts.image_side,
        mask_candidates,
    })
}

fn bind_no_memory(source: &AdmittedSafeTensors, width: usize) -> Result<Parameter> {
    let prefix = decoder_namespace(source)?
        .strip_suffix("mask_decoder.")
        .context("resolve tracker no-memory weight namespace")?;
    let key = format!("{prefix}no_memory_embedding");
    Roles::new(source, &key, Some(DataType::Float32))?.take_parameter(&key, &[1, 1, width])
}

impl Decoder {
    fn bind_masks(
        &self,
        source: &AdmittedSafeTensors,
        multimask_output: Option<bool>,
    ) -> Result<(TwoWayMaskDecoder, MaskSelection, usize)> {
        let namespace = decoder_namespace(source)?;
        let transformer = self.bind(source)?;
        let width = transformer.width.get();
        let count = self.num_multimask_outputs.map_or(3, NonZeroUsize::get);
        let iou_width = self.iou_head_hidden_dim.map_or(256, NonZeroUsize::get);
        let iou_depth = self.iou_head_depth.map_or(3, NonZeroUsize::get);
        ensure!(
            width.is_multiple_of(8)
                && count < 64
                && iou_depth <= 64
                && i64::try_from(iou_width).is_ok(),
            "SAM3 tracker mask decoder needs width divisible by eight, fewer than 64 multimasks, and an Int64 IoU width with at most 64 layers"
        );
        let count = count + 1;
        let mut roles = Roles::in_namespace(
            source,
            namespace,
            "mask_tokens.weight",
            Some(DataType::Float32),
        )?;
        let output_tokens = [
            roles.take_parameter("obj_score_token.weight", &[1, width])?,
            roles.take_parameter("iou_token.weight", &[1, width])?,
            roles.take_parameter("mask_tokens.weight", &[count, width])?,
        ];
        let upscale = [
            convolution(
                &mut roles,
                "upscale_conv1",
                [width, width / 4, 2, 2],
                width / 4,
            )?,
            convolution(
                &mut roles,
                "upscale_conv2",
                [width / 4, width / 8, 2, 2],
                width / 8,
            )?,
        ];
        let skips = [
            convolution(&mut roles, "conv_s0", [width / 8, width, 1, 1], width / 8)?,
            convolution(&mut roles, "conv_s1", [width / 4, width, 1, 1], width / 4)?,
        ];
        let upscale_norm = LayerNorm::new(
            roles.take_parameter("upscale_layer_norm.weight", &[width / 4])?,
            Some(roles.take_parameter("upscale_layer_norm.bias", &[width / 4])?),
            1e-6,
            DataType::Float32,
        )?;
        let hypernetworks = (0..count)
            .map(|i| {
                feed_forward(
                    &mut roles,
                    &format!("output_hypernetworks_mlps.{i}"),
                    width,
                    width,
                    width / 8,
                    3,
                )
            })
            .collect::<Result<_>>()?;
        let component = TwoWayMaskDecoder {
            transformer,
            output_tokens,
            upscale,
            upscale_norm,
            skips,
            hypernetworks,
            iou: feed_forward(
                &mut roles,
                "iou_prediction_head",
                width,
                iou_width,
                count,
                iou_depth,
            )?,
            object_score: feed_forward(&mut roles, "pred_obj_score_head", width, width, 1, 3)?,
        };
        if let Some(key) = roles
            .source
            .keys()
            .find(|name| !name.starts_with("transformer."))
        {
            anyhow::bail!(
                "unexpected SAM3 tracker mask decoder tensor {namespace}{key}; restore the weights matching the decoder config"
            );
        }
        let (selection, mask_candidates) = match multimask_output {
            None => (MaskSelection::All, count),
            Some(true) => (MaskSelection::Multimask, count - 1),
            Some(false) if self.dynamic_multimask_via_stability.unwrap_or(true) => (
                MaskSelection::StableSingle {
                    delta: self.dynamic_multimask_stability_delta.unwrap_or(0.05),
                    threshold: self.dynamic_multimask_stability_thresh.unwrap_or(0.98),
                },
                1,
            ),
            Some(false) => (MaskSelection::Single, 1),
        };
        Ok((component, selection, mask_candidates))
    }
}

fn convolution(
    roles: &mut Roles<'_>,
    name: &str,
    shape: [usize; 4],
    out: usize,
) -> Result<[Parameter; 2]> {
    Ok([
        roles.take_parameter(&format!("{name}.weight"), &shape)?,
        roles.take_parameter(&format!("{name}.bias"), &[out])?,
    ])
}

/// Import the unconditioned two-way transformer of the SAM3 tracker mask
/// decoder. Feed prepared `[prompt_batch, tokens, width]` point embeddings
/// (including output tokens) and raster `[prompt_batch, pixels, width]`
/// image embeddings (including dense prompts) and positions. Repeat image
/// rows per prompt set before calling. This does not decode or select masks.
pub fn import_sam3_tracker_two_way_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerTwoWay> {
    import_sam3_tracker_guided_two_way_checkpoint(
        directory,
        admission,
        TwoWayGuidance::default(),
        options,
    )
}

/// Import the two-way transformer with the selected Float32 target guidance
/// inputs. Similarity is an additive attention bias, not a visibility mask.
pub fn import_sam3_tracker_guided_two_way_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    guidance: TwoWayGuidance,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerTwoWay> {
    let bytes = vision_config(directory, options)?;
    let config = read_config(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = config.bind(&source)?;
    let graph = component
        .build_with_guidance(guidance, options.graph_limits)
        .context("build the SAM3 tracker two-way transformer")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_two_way",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerTwoWay {
        graph: artifact.into_parts().0,
        weights,
        width: component.width.get(),
    })
}

fn read_config(bytes: &[u8]) -> Result<Decoder> {
    read_config_for(bytes, false)
}

fn read_config_for(bytes: &[u8], video: bool) -> Result<Decoder> {
    let (model, architecture, nested) = if video {
        (
            "sam3_tracker_video",
            "Sam3TrackerVideoModel",
            "sam3_tracker_video_mask_decoder",
        )
    } else {
        (
            "sam3_tracker",
            "Sam3TrackerModel",
            "sam3_tracker_mask_decoder",
        )
    };
    ensure!(
        checkpoint_identity(bytes)?.model_type == model,
        "SAM3 tracker two-way attention requires a built-in {architecture} checkpoint"
    );
    let config: Config =
        serde_json::from_slice(bytes).context("read SAM3 tracker decoder config")?;
    let decoder = config.mask_decoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a,[name] if name == architecture))
            && decoder
                .model_type
                .as_deref()
                .is_none_or(|name| name.is_empty() || name == nested)
            && decoder.auto_map.is_none(),
        "SAM3 tracker two-way attention requires original tracker and mask decoder configs without custom code"
    );
    let root_dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let dtype = declared_dtype(decoder.dtype.as_deref(), decoder.torch_dtype.as_deref())?;
    ensure!(
        [root_dtype, dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 tracker two-way attention requires original Float32 weights, got model dtype {root_dtype:?} and decoder dtype {dtype:?}"
    );
    Ok(decoder)
}

impl Decoder {
    fn bind(&self, source: &AdmittedSafeTensors) -> Result<TwoWaySpatialAttention> {
        let width = self.hidden_size.unwrap_or(NonZeroUsize::new(256).unwrap());
        let c = width.get();
        let heads = self
            .num_attention_heads
            .unwrap_or(NonZeroUsize::new(8).unwrap());
        let rate = self.attention_downsample_rate.map_or(2, NonZeroUsize::get);
        let d = c / rate;
        let depth = self.num_hidden_layers.map_or(2, NonZeroUsize::get);
        let inner = self.mlp_dim.map_or(2048, NonZeroUsize::get);
        ensure!(
            depth <= 64
                && d > 0
                && c.is_multiple_of(heads.get())
                && d.is_multiple_of(heads.get())
                && [c, inner].into_iter().all(|n| i64::try_from(n).is_ok()),
            "SAM3 tracker width={c}, heads={heads}, downsample_rate={rate}, mlp_dim={inner}, layers={depth} must give positive Int64 widths divisible by heads and at most 64 layers"
        );
        let namespace = decoder_namespace(source)?;
        let transformer = format!("{namespace}transformer.");
        let mut roles = Roles::in_namespace(
            source,
            &transformer,
            "layer_norm_final_attn.weight",
            Some(DataType::Float32),
        )?;
        let layers = (0..depth)
            .map(|i| {
                let stem = |name: &str| format!("layers.{i}.{name}");
                Ok(TwoWaySpatialLayer {
                    self_attention: attention(&mut roles, &stem("self_attn"), c, c)?,
                    token_to_image: attention(
                        &mut roles,
                        &stem("cross_attn_token_to_image"),
                        c,
                        d,
                    )?,
                    image_to_token: attention(
                        &mut roles,
                        &stem("cross_attn_image_to_token"),
                        c,
                        d,
                    )?,
                    norms: [
                        norm(&mut roles, &stem("layer_norm1"), c)?,
                        norm(&mut roles, &stem("layer_norm2"), c)?,
                        norm(&mut roles, &stem("layer_norm3"), c)?,
                        norm(&mut roles, &stem("layer_norm4"), c)?,
                    ],
                    mlp: feed_forward(&mut roles, &stem("mlp"), c, inner, c, depth)?,
                })
            })
            .collect::<Result<_>>()?;
        let final_attention = attention(&mut roles, "final_attn_token_to_image", c, d)?;
        let final_norm = norm(&mut roles, "layer_norm_final_attn", c)?;
        if let Some(key) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected SAM3 tracker transformer tensor {transformer}{key}; restore the weights matching the layer configuration"
            );
        }
        Ok(TwoWaySpatialAttention {
            width,
            heads,
            layers,
            final_attention,
            final_norm,
        })
    }
}

fn decoder_namespace(source: &AdmittedSafeTensors) -> Result<&'static str> {
    let namespaces = ["mask_decoder.", "tracker_model.mask_decoder."];
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        for (found, prefix) in present.iter_mut().zip(namespaces) {
            *found |= key.starts_with(prefix);
        }
    }
    match present {
        [true, false] => Ok(namespaces[0]),
        [false, true] => Ok(namespaces[1]),
        _ => anyhow::bail!(
            "SAM3 tracker requires exactly one original mask_decoder namespace (canonical/wrapped presence: {present:?}); restore a complete, unmixed checkpoint"
        ),
    }
}

fn attention(
    roles: &mut Roles<'_>,
    name: &str,
    width: usize,
    inner: usize,
) -> Result<PromptAttention> {
    Ok(PromptAttention {
        query: linear(roles, &format!("{name}.q_proj"), inner, width)?,
        key: linear(roles, &format!("{name}.k_proj"), inner, width)?,
        value: linear(roles, &format!("{name}.v_proj"), inner, width)?,
        output: linear(roles, &format!("{name}.o_proj"), width, inner)?,
    })
}

fn feed_forward(
    roles: &mut Roles<'_>,
    name: &str,
    input: usize,
    hidden: usize,
    output: usize,
    depth: usize,
) -> Result<SpatialFeedForward> {
    Ok(SpatialFeedForward {
        input: linear(roles, &format!("{name}.proj_in"), hidden, input)?,
        middle: (0..depth.saturating_sub(2))
            .map(|i| linear(roles, &format!("{name}.layers.{i}"), hidden, hidden))
            .collect::<Result<_>>()?,
        output: linear(roles, &format!("{name}.proj_out"), output, hidden)?,
    })
}
