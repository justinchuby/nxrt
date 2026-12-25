use super::{Size, square_patch_grid, step3p7_projector::validate_auto_map};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::clip::raster_patch_stem::RasterPatchStem, nn::LayerNorm};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

const PREFIX: &str = "vision_model.";
const REQUIRED: [&str; 4] = [
    "conv1.weight",
    "positional_embedding",
    "ln_pre.weight",
    "ln_pre.bias",
];

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    #[serde(alias = "width")]
    hidden_size: Option<NonZeroUsize>,
    num_channels: Option<NonZeroUsize>,
    use_cls_token: Option<bool>,
    use_ln_pre: Option<bool>,
    use_abs_posemb: Option<bool>,
    layer_norm_eps: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedStep3p7Stem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub dtype: DataType,
}

/// Import Step 3.7 Flash's native-resolution patch stem, absolute position
/// table and pre-LayerNorm. Pass normalized Float32 NCHW `pixel_values`.
/// `patch_embeddings` contains only raster patch rows in checkpoint dtype.
pub fn import_step3p7_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Stem> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 patch stem does not take a language context_limit; provide a native tile"
    );
    let cfg: Config =
        serde_json::from_slice(&read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?)
            .context("read the original Step3.7 vision stem config")?;
    let v = cfg.vision_config;
    let channels = v.num_channels.map_or(3, NonZeroUsize::get);
    ensure!(
        cfg.model_type == "step3p7"
            && v.model_type == "perception_encoder"
            && channels == 3
            && cfg
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["Step3p7ForConditionalGeneration"] || a == ["Step3p7Model"])
            && v.use_cls_token != Some(true)
            && v.use_ln_pre != Some(false)
            && v.use_abs_posemb != Some(false),
        "Step3.7 patch stem requires the original RGB perception encoder with pre-LayerNorm and absolute positions but no class token"
    );
    validate_auto_map(cfg.auto_map.as_ref())?;
    let (image, patch, rows) = square_patch_grid(
        "Step3.7 patch stem",
        v.image_size.as_ref().unwrap_or(&Size::Scalar(728)),
        v.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
        Some(channels),
        0,
    )?;
    let h = v.hidden_size.map_or(1536, NonZeroUsize::get);
    let epsilon = v.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Step3.7 layer_norm_eps must be finite and positive, got {epsilon}"
    );
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let keys = REQUIRED.map(|key| format!("{PREFIX}{key}"));
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Step3.7 SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Step3.7 SafeTensors index")?;
        index.open_selected(directory, keys.iter().map(String::as_str), admission.clone())
            .context("open original Step3.7 patch stem weights; restore the original visual shard named by the index")?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let mut roles = Roles::in_namespace(&source, PREFIX, REQUIRED[0], dtype)?;
    let dtype = roles.dtype;
    ensure!(
        !roles.source.contains_key("conv1.bias") && !roles.source.contains_key("class_embedding"),
        "Step3.7 patch stem needs the original biasless patch convolution and no class embedding"
    );
    let patch_weight = roles.take_parameter(REQUIRED[0], &[h, channels, patch, patch])?;
    let positions = roles.take_parameter(REQUIRED[1], &[rows, h])?;
    let pre_norm = LayerNorm::new(
        roles.take_parameter(REQUIRED[2], &[h])?,
        Some(roles.take_parameter(REQUIRED[3], &[h])?),
        epsilon,
        DataType::Float32,
    )?;
    let graph = RasterPatchStem {
        image_size: NonZeroUsize::new(image).context("Step3.7 needs a nonempty image grid")?,
        channels,
        hidden: h,
        dtype,
        patch_size: NonZeroUsize::new(patch).context("Step3.7 needs a nonempty patch size")?,
        patch_weight,
        patch_bias: None,
        class_token: None,
        positions,
        pre_norm: Some(pre_norm),
    }
    .build(options.graph_limits)
    .context("build the Step3.7 patch stem with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "step3p7_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Stem {
        graph: artifact.into_parts().0,
        weights,
        image_size: image,
        dtype,
    })
}
