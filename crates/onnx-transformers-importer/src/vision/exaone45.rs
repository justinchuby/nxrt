mod text;
mod tower;

pub use text::{ImportedExaone45Text, import_exaone45_text_checkpoint};
pub use tower::{Exaone45VisionInputs, ImportedExaone45Vision, import_exaone45_vision_checkpoint};

use super::Size;
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        AxialRmsNorm,
        patch_merger::{AxialPatchMerger, PatchNorm},
        patch_projection::VideoPatchProjection,
    },
    nn::Linear,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("exaone4_5")
    .with_explicit_component("import_exaone45_vision_checkpoint");
pub(crate) const VISION_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("exaone4_5_vision")
        .with_explicit_component("import_exaone45_vision_checkpoint");
const PARENT_VISION: &str = "model.visual.";
const REQUIRED: [&str; 5] = [
    "ln_q.weight",
    "mlp.0.weight",
    "mlp.0.bias",
    "mlp.2.weight",
    "mlp.2.bias",
];

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    vision_config: Vision,
    text_config: Option<serde_json::Value>,
    image_token_id: Option<i64>,
    video_token_id: Option<i64>,
    tie_word_embeddings: Option<bool>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    out_hidden_size: NonZeroUsize,
    spatial_merge_size: NonZeroUsize,
    in_channels: Option<NonZeroUsize>,
    patch_size: Option<Size>,
    temporal_patch_size: Option<Size>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(flatten)]
    tower: tower::TowerConfig,
}

#[derive(Deserialize)]
struct StandaloneVision {
    architectures: Option<Vec<String>>,
    #[serde(flatten)]
    vision: Vision,
}

fn read_vision(directory: &Path) -> Result<(Vision, Option<DataType>, &'static str)> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    if checkpoint_identity(&bytes)?.model_type == "exaone4_5_vision" {
        let config: StandaloneVision = serde_json::from_slice(&bytes)
            .context("read standalone EXAONE 4.5 vision configuration")?;
        ensure!(
            config
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["Exaone4_5_VisionModel"]),
            "standalone EXAONE 4.5 vision requires Exaone4_5_VisionModel, got {:?}",
            config.architectures
        );
        let vision = config.vision;
        let dtype = declared_dtype(vision.dtype.as_deref(), vision.torch_dtype.as_deref())?;
        Ok((vision, dtype, ""))
    } else {
        let config = Config::parse(&bytes)?;
        let dtype = config.dtype()?;
        Ok((config.vision_config, dtype, PARENT_VISION))
    }
}

impl Config {
    fn read(directory: &Path) -> Result<Self> {
        Self::parse(&read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?)
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        let config: Self = serde_json::from_slice(bytes)
            .context("read the original EXAONE 4.5 parent and vision configuration")?;
        ensure!(
            config.model_type == "exaone4_5"
                && config.vision_config.model_type == "exaone4_5_vision"
                && config.architectures.as_deref().is_none_or(|a| {
                    a == ["Exaone4_5_ForConditionalGeneration"] || a == ["Exaone4_5_Model"]
                }),
            "EXAONE 4.5 vision requires the original EXAONE 4.5 multimodal parent and vision config"
        );
        Ok(config)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        let v = &self.vision_config;
        Ok(
            declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
                self.dtype.as_deref(),
                self.torch_dtype.as_deref(),
            )?),
        )
    }
}

fn open_vision_weights(
    directory: &Path,
    keys: &[String],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    if directory
        .join(INDEX)
        .try_exists()
        .context("inspect EXAONE 4.5 weight index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original EXAONE 4.5 SafeTensors index")?;
        index
            .open_selected(directory, keys.iter().map(String::as_str), admission)
            .context(
                "open EXAONE 4.5 vision weights; restore the original shard named in the index",
            )
    } else {
        open_checkpoint_weights(directory, admission)
    }
}

pub struct ImportedExaone45Merger {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub spatial_merge_size: NonZeroUsize,
}

/// Import only the original EXAONE 4.5 standalone or parent vision merger.
/// Feed checkpoint-precision `patch_hidden_states` of shape
/// `[merged_patches, spatial_merge_size², hidden_size]`, with patches in
/// row-major order within each block. The output preserves block order.
pub fn import_exaone45_merger_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedExaone45Merger> {
    ensure!(
        options.context_limit.is_none(),
        "EXAONE 4.5 vision merger does not take a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let source = open_vision_weights(directory, &merger_keys(prefix), admission.clone())?;
    let merger = bind_merger(&v, &source, dtype, prefix)?;
    let graph = merger
        .build(options.graph_limits)
        .context("build the EXAONE 4.5 vision merger with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "exaone45_merger",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedExaone45Merger {
        graph: artifact.into_parts().0,
        weights,
        dtype: merger.dtype,
        spatial_merge_size: v.spatial_merge_size,
    })
}

fn merger_keys(prefix: &str) -> [String; REQUIRED.len()] {
    REQUIRED.map(|key| format!("{prefix}merger.{key}"))
}

fn affine(roles: &mut Roles<'_>, stem: &str, out: usize, inp: usize) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{stem}.weight"), &[out, inp])?,
        Some(roles.take_parameter(&format!("{stem}.bias"), &[out])?),
        DataType::Float32,
    )?)
}

fn bind_merger(
    v: &Vision,
    source: &AdmittedSafeTensors,
    dtype: Option<DataType>,
    prefix: &str,
) -> Result<AxialPatchMerger> {
    let hidden = v.hidden_size.get();
    let output = v.out_hidden_size.get();
    let group =
        v.spatial_merge_size.get().checked_pow(2).context(
            "EXAONE 4.5 spatial_merge_size squared exceeds the supported patch group size",
        )?;
    let wide = hidden
        .checked_mul(group)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("EXAONE 4.5 hidden_size times patch group size must fit Int64")?;
    ensure!(
        i64::try_from(output).is_ok(),
        "EXAONE 4.5 vision out_hidden_size must fit Int64"
    );
    let namespace = format!("{prefix}merger.");
    let mut roles = Roles::in_namespace(source, &namespace, "ln_q.weight", dtype)?;
    let dtype = roles.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "EXAONE 4.5 merger storage {dtype:?} is unsupported; use the original BFloat16 or Float32 weights"
    );
    let norm = AxialRmsNorm {
        weight: roles.take_parameter("ln_q.weight", &[hidden])?,
        epsilon: 1e-6,
    };
    let merger = AxialPatchMerger {
        hidden,
        group,
        dtype,
        norm: PatchNorm::Rms(norm),
        input: affine(&mut roles, "mlp.0", wide, wide)?,
        output: affine(&mut roles, "mlp.2", output, wide)?,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected EXAONE 4.5 merger tensor {:?}; restore the original merger weights",
        roles.source.keys().next(),
    );
    Ok(merger)
}

pub struct ImportedExaone45PatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 4],
}

/// Import only EXAONE 4.5's original biasless video patch projection.
/// `pixel_values` contains flattened Float32 patches in channel/time/height/width
/// order. `patch_embeddings` retains row order and checkpoint precision.
pub fn import_exaone45_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedExaone45PatchStem> {
    ensure!(
        options.context_limit.is_none(),
        "EXAONE 4.5 patch stem does not take a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let patch_shape = patch_shape(&v)?;
    let source = open_vision_weights(directory, &[patch_key(prefix)], admission.clone())?;
    let stem = bind_stem(&v, patch_shape, &source, dtype, prefix)?;
    let graph = stem
        .build(options.graph_limits)
        .context("build the EXAONE 4.5 patch stem with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "exaone45_patch_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedExaone45PatchStem {
        graph: artifact.into_parts().0,
        weights,
        dtype: stem.dtype(),
        patch_shape,
    })
}

fn patch_key(prefix: &str) -> String {
    format!("{prefix}patch_embed.proj.weight")
}

fn patch_shape(v: &Vision) -> Result<[usize; 4]> {
    let scalar = |value: Option<&Size>, default, field| -> Result<usize> {
        match value {
            None => Ok(default),
            Some(Size::Scalar(n)) if *n > 0 => Ok(*n),
            _ => anyhow::bail!(
                "EXAONE 4.5 {field} must be a positive scalar; use the original scalar patch config"
            ),
        }
    };
    let patch = scalar(v.patch_size.as_ref(), 14, "patch_size")?;
    let time = scalar(v.temporal_patch_size.as_ref(), 2, "temporal_patch_size")?;
    let channels = v.in_channels.map_or(3, NonZeroUsize::get);
    Ok([channels, time, patch, patch])
}

fn bind_stem(
    v: &Vision,
    [channels, time, height, width]: [usize; 4],
    source: &AdmittedSafeTensors,
    dtype: Option<DataType>,
    prefix: &str,
) -> Result<VideoPatchProjection> {
    let namespace = format!("{prefix}patch_embed.proj.");
    let mut roles = Roles::in_namespace(source, &namespace, "weight", dtype)?;
    let weight = roles.take_parameter(
        "weight",
        &[v.hidden_size.get(), channels, time, height, width],
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected EXAONE 4.5 patch projection tensor {:?}; restore the original biasless Conv3d",
        roles.source.keys().next(),
    );
    VideoPatchProjection::new(weight).context("configure the EXAONE 4.5 patch projection")
}
