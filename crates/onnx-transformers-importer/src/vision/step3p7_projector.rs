use super::{Size, square_patch_grid};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::spatial_conv::{RasterConvProjector, SpatialProjection},
    nn::Linear,
};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};

const ENTRY: &str = "import_step3p7_projected_vision_checkpoint";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("step3p7").with_explicit_component(ENTRY);

const RELEASE_MAP: [(&str, &str); 3] = [
    ("AutoConfig", "configuration_step3p7.Step3p7Config"),
    ("AutoProcessor", "processing_step3.Step3VLProcessor"),
    (
        "AutoModelForCausalLM",
        "modeling_step3p7.Step3p7ForConditionalGeneration",
    ),
];

pub(super) fn validate_auto_map(map: Option<&BTreeMap<String, String>>) -> Result<()> {
    ensure!(
        map.is_none_or(|map| map.len() == RELEASE_MAP.len()
            && RELEASE_MAP
                .iter()
                .all(|&(key, value)| map.get(key).is_some_and(|v| v == value))),
        "Step3.7 auto_map differs from the published metadata; use the original checkpoint or built-in config"
    );
    Ok(())
}

const LAYOUTS: [[&str; 3]; 3] = [
    [
        "vision_model.vit_downsampler1",
        "vision_model.vit_downsampler2",
        "vit_large_projector",
    ],
    [
        "model.vision_model.downsampler1",
        "model.vision_model.downsampler2",
        "model.multi_modal_projector",
    ],
    [
        "vision_model.downsampler1",
        "vision_model.downsampler2",
        "multi_modal_projector",
    ],
];

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    text_config: Text,
    projector_bias: Option<bool>,
    understand_projector_stride: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: Option<String>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    #[serde(alias = "width")]
    hidden_size: Option<usize>,
    use_cls_token: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
}

fn layout(mut contains: impl FnMut(&str) -> bool, bias: bool) -> Result<[&'static str; 3]> {
    let mut choices = LAYOUTS
        .into_iter()
        .filter(|[first, _, _]| contains(&format!("{first}.weight")));
    let (Some(stems), None) = (choices.next(), choices.next()) else {
        bail!(
            "Step3.7 requires exactly one original downsampler/projector namespace; restore its unmodified weights"
        );
    };
    let bias_name = format!("{}.bias", stems[2]);
    ensure!(
        contains(&bias_name) == bias,
        "Step3.7 projector_bias={bias} disagrees with {bias_name:?}; restore the original config and affine weights"
    );
    Ok(stems)
}

pub struct ImportedStep3p7Projector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_grid: usize,
    pub dtype: DataType,
}

/// Import only Step3.7's two spatial downsamplers and affine projector.
/// Feed pre-downsample `image_features` in raster order and checkpoint dtype.
pub fn import_step3p7_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Projector> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 visual projector does not take a language context_limit; provide a complete patch raster"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let geometry = ProjectorGeometry::read(&bytes)?;
    let (source, names) = if directory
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
        let names = geometry.layout(|key| index.weight_map.contains_key(key))?;
        let required = geometry.keys(names);
        let source = index.open_selected(directory, required.iter().map(String::as_str), admission.clone())
            .context("admit the original Step3.7 projector shards; restore the vision files named by the index")?;
        (source, names)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let names = geometry.layout(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, names)
    };
    let projector = geometry.bind(&source, names)?;
    let graph = projector
        .build(options.graph_limits)
        .context("build the Step3.7 raster projector with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "step3p7_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Projector {
        graph: artifact.into_parts().0,
        weights,
        input_grid: projector.grid[0],
        dtype: projector.dtype,
    })
}

pub(super) struct ProjectorGeometry {
    input_grid: usize,
    hidden: usize,
    wide: usize,
    output: usize,
    dtype: Option<DataType>,
    bias: bool,
}

impl ProjectorGeometry {
    pub(super) fn read(bytes: &[u8]) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(bytes).context(
            "read Step3.7 projector config; restore the original vision and text geometry",
        )?;
        let vision = cfg.vision_config;
        ensure!(
            cfg.model_type == "step3p7"
                && cfg.architectures.as_deref().is_none_or(
                    |a| a == ["Step3p7Model"] || a == ["Step3p7ForConditionalGeneration"]
                )
                && vision
                    .model_type
                    .as_deref()
                    .is_none_or(|t| matches!(t, "step3p5_vision" | "perception_encoder")),
            "Step3.7 projector requires the original Step3p7 parent and vision configuration"
        );
        validate_auto_map(cfg.auto_map.as_ref())?;
        ensure!(
            vision.use_cls_token != Some(true)
                && cfg.understand_projector_stride.is_none_or(|n| n == 2),
            "Step3.7 projector requires a patch-only grid and stride-2 stages; restore the original visual config"
        );
        let (image, patch, _) = square_patch_grid(
            "Step3.7",
            vision.image_size.as_ref().unwrap_or(&Size::Scalar(728)),
            vision.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
            None,
            0,
        )?;
        let input_grid = image / patch;
        let hidden = vision.hidden_size.unwrap_or(1536);
        let wide = hidden
        .checked_mul(4)
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context(
            "Step3.7 vision hidden_size must be positive with four times its width fitting Int64",
        )?;
        let output = cfg.text_config.hidden_size;
        ensure!(
            output > 0 && i64::try_from(output).is_ok(),
            "Step3.7 text_config.hidden_size must be a positive Int64, got {output}"
        );
        let parent = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
        let dtype =
            declared_dtype(vision.dtype.as_deref(), vision.torch_dtype.as_deref())?.or(parent);
        Ok(Self {
            input_grid,
            hidden,
            wide,
            output,
            dtype,
            bias: cfg.projector_bias.unwrap_or(false),
        })
    }

    pub(super) fn layout(&self, contains: impl FnMut(&str) -> bool) -> Result<[&'static str; 3]> {
        layout(contains, self.bias)
    }

    pub(super) fn keys(&self, [first, second, projector]: [&str; 3]) -> Vec<String> {
        let mut required = vec![
            format!("{first}.weight"),
            format!("{first}.bias"),
            format!("{second}.weight"),
            format!("{second}.bias"),
            format!("{projector}.weight"),
        ];
        if self.bias {
            required.push(format!("{projector}.bias"));
        }
        required
    }

    pub(super) fn bind(
        &self,
        source: &AdmittedSafeTensors,
        [first, second, projector]: [&str; 3],
    ) -> Result<RasterConvProjector> {
        let Self {
            input_grid,
            hidden,
            wide,
            output,
            dtype,
            bias,
        } = *self;
        let mut roles = Roles::new(source, &format!("{first}.weight"), dtype)?;
        let dtype = roles.dtype;
        ensure!(
            matches!(dtype, DataType::Float32 | DataType::BFloat16),
            "Step3.7 projector storage {dtype:?} is unsupported; use the released BFloat16 or an original Float32 checkpoint"
        );
        let mut conv = |stem, out, inp| -> Result<_> {
            Ok(SpatialProjection {
                weight: roles.take(&format!("{stem}.weight"), &[out, inp, 3, 3])?,
                bias: roles.take(&format!("{stem}.bias"), &[out])?,
                stride: 2,
                padding: 1,
                groups: 1,
            })
        };
        let stages = vec![
            conv(first, wide / 2, hidden)?,
            conv(second, wide, wide / 2)?,
        ];
        let projection = Linear::new(
            roles.take_parameter(&format!("{projector}.weight"), &[output, wide])?,
            bias.then(|| roles.take_parameter(&format!("{projector}.bias"), &[output]))
                .transpose()?,
            dtype,
        )?;
        Ok(RasterConvProjector {
            grid: [input_grid; 2],
            channels: hidden,
            dtype,
            stages,
            tensors: roles.bindings,
            projection,
        })
    }
}
