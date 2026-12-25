use super::{Size, qianfan_projector::open_visual_shard, square_patch_grid};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    clip::raster_patch_stem::RasterPatchStem, spatial_conv::SpatialProjection,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const PREFIX: &str = "vision_model.embeddings.";
const REQUIRED: [&str; 4] = [
    "patch_embedding.weight",
    "patch_embedding.bias",
    "class_embedding",
    "position_embedding",
];

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    force_image_size: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    num_channels: Option<NonZeroUsize>,
    use_absolute_position_embeddings: Option<bool>,
    use_mask_token: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedQianfanOcrStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: NonZeroUsize,
    pub dtype: DataType,
}

/// Import the original Qianfan OCR patch convolution, class token and position table.
/// Pass normalized Float32 `pixel_values` at training resolution in NCHW order.
/// `patch_embeddings` contains the class token followed by raster patch rows.
pub fn import_qianfan_ocr_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQianfanOcrStem> {
    ensure!(
        options.context_limit.is_none(),
        "Qianfan OCR patch stem does not take a language context_limit; provide a native tile"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "qianfan_ocr",
        "Qianfan OCR patch stem requires the original qianfan_ocr parent config"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read Qianfan OCR patch stem geometry")?;
    let v = cfg.vision_config;
    let channels = v.num_channels.map_or(3, NonZeroUsize::get);
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["QianfanOCRModel"] || a == ["QianfanOCRForConditionalGeneration"])
            && v.model_type == "qianfan_ocr_vision"
            && channels == 3
            && v.use_absolute_position_embeddings != Some(false)
            && v.use_mask_token != Some(true),
        "Qianfan OCR patch stem requires the original unmasked RGB vision config with a class token and learned positions"
    );
    let default_size = Size::Scalar(cfg.force_image_size.unwrap_or(448));
    let (image, patch, tokens) = square_patch_grid(
        "Qianfan OCR patch stem",
        v.image_size.as_ref().unwrap_or(&default_size),
        v.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
        Some(channels),
        1,
    )?;
    ensure!(
        cfg.force_image_size.is_none_or(|n| n == image),
        "Qianfan OCR force_image_size disagrees with vision image_size {image}; use the original crop geometry"
    );
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Qianfan OCR SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read original Qianfan OCR SafeTensors index")?;
        let keys = REQUIRED.map(|key| format!("{PREFIX}{key}"));
        open_visual_shard(directory, &index, &keys, admission.clone())?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let mut roles = Roles::in_namespace(&source, PREFIX, REQUIRED[0], dtype)?;
    let dtype = roles.dtype;
    let hidden = v.hidden_size.get();
    let projection = SpatialProjection {
        weight: roles.take(REQUIRED[0], &[hidden, channels, patch, patch])?,
        bias: roles.take(REQUIRED[1], &[hidden])?,
        stride: patch,
        padding: 0,
        groups: 1,
    };
    let class_token = roles.take_parameter(REQUIRED[2], &[1, 1, hidden])?;
    let positions = roles.take_parameter(REQUIRED[3], &[1, tokens, hidden])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Qianfan OCR patch stem tensor {:?}; restore the four original embedding weights",
        roles.source.keys().next()
    );
    let image_size = NonZeroUsize::new(image).context("Qianfan OCR needs a nonempty image grid")?;
    let graph = RasterPatchStem {
        image_size,
        channels,
        hidden,
        dtype,
        projection,
        tensors: roles.bindings,
        class_token,
        positions,
    }
    .build(options.graph_limits)
    .context("build the Qianfan OCR patch stem with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "qianfan_ocr_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedQianfanOcrStem {
        graph: artifact.into_parts().0,
        weights,
        image_size,
        dtype,
    })
}
