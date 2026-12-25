use super::{Size, square_patch_grid};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, SafeTensorsLayout, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::clip::raster_mlp_projector::RasterMlpProjector,
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const ENTRY: &str = "import_qianfan_ocr_projected_vision_checkpoint";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("qianfan_ocr").with_explicit_component(ENTRY);

const ROLE_LAYOUTS: [[&str; 3]; 3] = [
    ["mlp1.0", "mlp1.1", "mlp1.3"],
    [
        "model.multi_modal_projector.layer_norm",
        "model.multi_modal_projector.linear_1",
        "model.multi_modal_projector.linear_2",
    ],
    [
        "multi_modal_projector.layer_norm",
        "multi_modal_projector.linear_1",
        "multi_modal_projector.linear_2",
    ],
];

#[derive(Deserialize)]
struct ShapeConfig {
    hidden_size: Option<NonZeroUsize>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    vision_config: ShapeConfig,
    text_config: ShapeConfig,
    downsample_ratio: Option<f64>,
    force_image_size: Option<usize>,
    ps_version: Option<String>,
    projector_hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub(super) fn roles(mut contains: impl FnMut(&str) -> bool) -> Result<[&'static str; 3]> {
    let mut found = ROLE_LAYOUTS
        .into_iter()
        .filter(|[norm, _, _]| contains(&format!("{norm}.weight")));
    let (Some(stems), None) = (found.next(), found.next()) else {
        bail!(
            "Qianfan OCR requires exactly one original projector namespace; restore its norm and Linear weights"
        );
    };
    Ok(stems)
}

pub(super) fn role_keys(names: [&str; 3]) -> impl Iterator<Item = String> {
    names
        .into_iter()
        .flat_map(|stem| ["weight", "bias"].map(|suffix| format!("{stem}.{suffix}")))
}

pub(super) fn open_visual_shard(
    directory: &Path,
    index: &ShardIndex,
    keys: &[String],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    let first = keys
        .first()
        .context("Qianfan OCR needs at least one visual tensor role")?;
    let member = index.weight_map.get(first).with_context(|| {
        format!("Qianfan OCR index is missing {first:?}; restore the original index")
    })?;
    for key in keys {
        ensure!(
            index.weight_map.get(key) == Some(member),
            "Qianfan OCR index must locate {key:?} in the same original visual shard {member:?}; restore the released layout"
        );
    }
    // The release has stale index locations for unrelated text tensors in this shard.
    AdmittedSafeTensors::open(directory, SafeTensorsLayout::Single(member), 1, admission)
        .context("admit the original Qianfan OCR visual shard")
}

pub struct ImportedQianfanOcrProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_grid: usize,
    pub dtype: DataType,
}

/// Import Qianfan OCR's v2 patch shuffle and multimodal MLP.
/// Feed pre-projector patch rows, without the class token, in checkpoint dtype.
pub fn import_qianfan_ocr_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQianfanOcrProjector> {
    ensure!(
        options.context_limit.is_none(),
        "Qianfan OCR projector does not take a language context_limit; provide a native patch grid"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "qianfan_ocr",
        "Qianfan OCR projector requires the original qianfan_ocr parent config"
    );
    let (source, names) = if directory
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
        let names = roles(|key| index.weight_map.contains_key(key))?;
        let source = open_visual_shard(
            directory,
            &index,
            &role_keys(names).collect::<Vec<_>>(),
            admission.clone(),
        )?;
        (source, names)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let names = roles(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, names)
    };
    let projector = bind_projector(&bytes, &source, names)?;
    let graph = projector
        .build(options.graph_limits)
        .context("build the Qianfan OCR patch projector with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "qianfan_ocr_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedQianfanOcrProjector {
        graph: artifact.into_parts().0,
        weights,
        input_grid: projector.grid.get(),
        dtype: projector.dtype,
    })
}

pub(super) fn bind_projector(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    [norm, first, second]: [&str; 3],
) -> Result<RasterMlpProjector> {
    let config: Config = serde_json::from_slice(bytes)
        .context("read Qianfan OCR projector geometry from the parent config")?;
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["QianfanOCRModel"] || a == ["QianfanOCRForConditionalGeneration"])
            && config.ps_version.as_deref().is_none_or(|s| s == "v2")
            && config
                .projector_hidden_act
                .as_deref()
                .is_none_or(|a| a == "gelu"),
        "Qianfan OCR projector supports the original v2 patch shuffle and exact GELU; restore the published projector configuration"
    );
    let v = config.vision_config;
    let default_size = Size::Scalar(config.force_image_size.unwrap_or(448));
    let (image, patch, _) = square_patch_grid(
        "Qianfan OCR",
        v.image_size.as_ref().unwrap_or(&default_size),
        v.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
        None,
        0,
    )?;
    ensure!(
        config.force_image_size.is_none_or(|n| n == image),
        "Qianfan OCR force_image_size disagrees with vision image_size {image}; use the original crop geometry"
    );
    let grid = NonZeroUsize::new(image / patch).context("Qianfan OCR tile must contain patches")?;
    let ratio = config.downsample_ratio.unwrap_or(0.5);
    let inv = ratio.recip();
    ensure!(
        inv.is_finite() && inv.fract() == 0. && inv >= 1. && inv <= grid.get() as f64,
        "Qianfan OCR downsample_ratio={ratio} must be reciprocal to a positive integer fitting the patch grid"
    );
    let merge =
        NonZeroUsize::new(inv as usize).context("Qianfan OCR merge factor must be positive")?;
    ensure!(
        grid.get().is_multiple_of(merge.get()),
        "Qianfan OCR merge factor {merge} must divide patch grid {grid}; restore original tile geometry"
    );
    let channels = v.hidden_size.unwrap_or(NonZeroUsize::new(1024).unwrap());
    let merged = merge
        .get()
        .checked_pow(2)
        .and_then(|n| n.checked_mul(channels.get()))
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Qianfan OCR merged feature width exceeds ONNX Int64")?;
    let output = config
        .text_config
        .hidden_size
        .context("Qianfan OCR needs text_config.hidden_size for the projector output")?
        .get();
    ensure!(
        i64::try_from(output).is_ok(),
        "Qianfan OCR text_config.hidden_size={output} exceeds ONNX Int64"
    );
    let declared = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(
        declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?,
    );

    let mut r = Roles::new(source, &format!("{norm}.weight"), declared)?;
    let dtype = r.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "Qianfan OCR projector storage {dtype:?} is unsupported; use the original BFloat16 or explicitly declared Float32 weights"
    );
    let norm = LayerNorm::new(
        r.take_parameter(&format!("{norm}.weight"), &[merged])?,
        Some(r.take_parameter(&format!("{norm}.bias"), &[merged])?),
        1e-5,
        dtype,
    )?;
    let mut linear = |stem, input| -> Result<Linear> {
        Ok(Linear::new(
            r.take_parameter(&format!("{stem}.weight"), &[output, input])?,
            Some(r.take_parameter(&format!("{stem}.bias"), &[output])?),
            dtype,
        )?)
    };
    let mlp = Mlp::new(
        linear(first, merged)?,
        linear(second, output)?,
        Activation::GeluErf,
    )?;
    Ok(RasterMlpProjector {
        grid,
        channels,
        merge,
        dtype,
        norm,
        mlp,
    })
}
