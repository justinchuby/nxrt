//! Source binding for the Mistral Large 4 patch merger and visual adapter.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, SafeTensorsLayout, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::indexed_patch_projector::IndexedPatchProjector,
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{collections::BTreeSet, num::NonZeroUsize, path::Path, sync::Arc};

const MODEL: &str = "mistral_large4";
const CONSOLIDATED: &str = "consolidated.safetensors.index.json";
const RELEASED: [&str; 4] = [
    "pre_mm_projector_norm.weight",
    "patch_merger.merging_layer.weight",
    "vision_language_adapter.w_in",
    "vision_language_adapter.w_out",
];
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(MODEL)
    .with_explicit_component("import_mistral_large4_projector_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    transformers_weights: Option<String>,
    vision_config: Vision,
    text_config: Text,
    spatial_merge_size: Option<usize>,
    projector_hidden_act: Option<String>,
    multimodal_projector_bias: Option<bool>,
    vision_feature_layer: Option<Layers>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Vision {
    hidden_size: usize,
    patch_size: usize,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    rms_norm_eps: Option<f32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Layers {
    One(i64),
    Many(Vec<i64>),
}

/// Raster geometry of the features supplied to the projector.
#[derive(Clone, Copy, Debug)]
pub struct MistralLarge4ProjectorLayout {
    patch: NonZeroUsize,
    merge: NonZeroUsize,
    area: NonZeroUsize,
}

pub struct MistralLarge4PatchIndices {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<i64>,
}

impl MistralLarge4ProjectorLayout {
    /// Prepare `[windows, merge_size²]` patch indices from pixel `(height, width)`
    /// pairs for a feature matrix of `patch_rows` rows. Ignore incomplete windows.
    pub fn patch_indices(
        self,
        image_sizes: &[(usize, usize)],
        patch_rows: usize,
        max_indices: usize,
    ) -> Result<MistralLarge4PatchIndices> {
        ensure!(
            !image_sizes.is_empty(),
            "Mistral projector needs at least one image size"
        );
        let patch = self.patch.get();
        let merge = self.merge.get();
        let mut length = 0usize;
        let mut rows = 0usize;
        for (i, &(h, w)) in image_sizes.iter().enumerate() {
            let (h, w) = (h / patch, w / patch);
            ensure!(
                h >= merge && w >= merge,
                "Mistral image {i} has a {h}x{w} patch grid, smaller than a {merge}x{merge} merge window"
            );
            length = h
                .checked_mul(w)
                .and_then(|n| length.checked_add(n))
                .filter(|&n| i64::try_from(n).is_ok())
                .context("Mistral projector packed raster exceeds Int64; split the image batch")?;
            rows = (h / merge)
                .checked_mul(w / merge)
                .and_then(|r| rows.checked_add(r))
                .context("Mistral projector window count overflows; split the image batch")?;
        }
        ensure!(
            length == patch_rows,
            "Mistral image sizes describe {length} patches, but image_features has {patch_rows}; use the original packed raster"
        );
        let columns = self.area.get();
        let count = rows.checked_mul(columns).filter(|&n| n <= max_indices)
            .with_context(|| format!("Mistral projector patch indices exceed the {max_indices}-entry budget; split the image batch"))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .context("allocate Mistral projector patch indices; reduce the image batch")?;
        let mut base = 0;
        for &(h, w) in image_sizes {
            let (h, w) = (h / patch, w / patch);
            for y in (0..h - h % merge).step_by(merge) {
                for x in (0..w - w % merge).step_by(merge) {
                    for dy in 0..merge {
                        for dx in 0..merge {
                            values.push((base + (y + dy) * w + x + dx) as i64);
                        }
                    }
                }
            }
            base += h * w;
        }
        Ok(MistralLarge4PatchIndices {
            rows,
            columns,
            values,
        })
    }
}

pub struct ImportedMistralLarge4Projector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub layout: MistralLarge4ProjectorLayout,
    pub dtype: DataType,
    pub vision_feature_layer: i64,
}

fn open_released(
    directory: &Path,
    bias: bool,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    let bytes = read_checkpoint_metadata(directory, CONSOLIDATED, 64 * 1024 * 1024)?;
    let mut index: ShardIndex = serde_json::from_slice(&bytes)
        .context("read the released Mistral consolidated SafeTensors index")?;
    let mut required: Vec<_> = RELEASED[..2]
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    for stem in &RELEASED[2..] {
        required.push(format!("{stem}.weight"));
        if bias {
            required.push(format!("{stem}.bias"));
        }
    }
    let members = required.iter().map(|key| {
        index.weight_map.get(key).cloned().with_context(|| format!(
            "Mistral consolidated checkpoint index lacks original projector tensor {key:?}; restore the released index"
        ))
    }).collect::<Result<BTreeSet<_>>>()?;
    // Keep the complete declaration for each admitted shard, not just projector keys.
    index
        .weight_map
        .retain(|_, member| members.contains(member));
    AdmittedSafeTensors::open(directory, SafeTensorsLayout::Indexed(&index.weight_map), 1024, admission)
        .context("admit the original Mistral projector shards; restore the files named by the consolidated index")
}

/// Import only the visual projector, preserving the checkpoint's weights and dtype.
/// Pass the selected single layer as packed raster `image_features` together
/// with the Int64 `patch_indices` produced by [`MistralLarge4ProjectorLayout`].
pub fn import_mistral_large4_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMistralLarge4Projector> {
    ensure!(
        options.context_limit.is_none(),
        "Mistral Large 4 projector has no text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == MODEL,
        "Mistral Large 4 projector requires model_type=mistral_large4; supply the original parent config"
    );
    let config: Config =
        serde_json::from_slice(&bytes).context("read Mistral Large 4 projector configuration")?;
    ensure!(config.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "MistralLarge4Model" || name == "MistralLarge4ForConditionalGeneration")),
        "unexpected Mistral Large 4 projector architectures {:?}; use the original parent config", config.architectures);
    let vision_feature_layer = match config.vision_feature_layer {
        None => -1,
        Some(Layers::One(i)) => i,
        Some(Layers::Many(layers)) => {
            let [layer] = layers.as_slice() else {
                anyhow::bail!(
                    "Mistral Large 4 patch merger requires one vision feature layer; restore the original selection"
                );
            };
            *layer
        }
    };
    let patch = NonZeroUsize::new(config.vision_config.patch_size)
        .context("Mistral Large 4 patch_size must be positive")?;
    let merge = NonZeroUsize::new(config.spatial_merge_size.unwrap_or(2))
        .context("Mistral Large 4 spatial_merge_size must be positive")?;
    let area = merge
        .get()
        .checked_pow(2)
        .and_then(NonZeroUsize::new)
        .context("Mistral Large 4 merge window area overflows Int64")?;
    let layout = MistralLarge4ProjectorLayout { patch, merge, area };
    let vision = config.vision_config.hidden_size;
    let text = config.text_config.hidden_size;
    let merged = vision.checked_mul(area.get()).filter(|&n| i64::try_from(n).is_ok())
        .context("Mistral Large 4 merged feature width exceeds ONNX Int64; restore the original geometry")?;
    ensure!(
        vision > 0 && text > 0 && i64::try_from(text).is_ok(),
        "Mistral Large 4 vision and text widths must be positive Int64 extents"
    );
    let epsilon = config.text_config.rms_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Mistral Large 4 text RMS epsilon must be finite and positive, got {epsilon}"
    );
    let activation = match config.projector_hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "unsupported Mistral Large 4 projector activation {other:?}; restore the source activation"
        ),
    };
    let bias = config.multimodal_projector_bias.unwrap_or(false);
    let (source, names) = match config.transformers_weights.as_deref() {
        Some(CONSOLIDATED) => (
            open_released(directory, bias, admission.clone())?,
            RELEASED.map(str::to_owned),
        ),
        Some(path) => anyhow::bail!(
            "unsupported Mistral Large 4 transformers_weights {path:?}; supply {CONSOLIDATED} or a canonical checkpoint without an override"
        ),
        None => {
            let source = open_checkpoint_weights(directory, admission.clone())?;
            let mut prefixes = ["multi_modal_projector.", "model.multi_modal_projector."]
                .into_iter()
                .filter(|p| {
                    let key = format!("{p}norm.weight");
                    source.tensors().any(|(name, _)| name == key)
                });
            let (Some(prefix), None) = (prefixes.next(), prefixes.next()) else {
                anyhow::bail!(
                    "Mistral Large 4 requires exactly one original multi_modal_projector.norm.weight namespace"
                );
            };
            (
                source,
                [
                    "norm.weight",
                    "patch_merger.merging_layer.weight",
                    "linear_1",
                    "linear_2",
                ]
                .map(|role| format!("{prefix}{role}")),
            )
        }
    };
    let [scale, merge, first, second] = names;
    let declared = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let mut roles = Roles::new(&source, &scale, declared)?;
    let dtype = roles.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "Mistral Large 4 projector needs original Float32 or BFloat16 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    let scale = roles.take_parameter(&scale, &[vision])?;
    let merge = Linear::new(
        roles.take_parameter(&merge, &[vision, merged])?,
        None,
        DataType::Float32,
    )?;
    let mut affine = |stem: &str, out, inp| -> Result<Linear> {
        let weight = roles.take_parameter(&format!("{stem}.weight"), &[out, inp])?;
        let bias = bias
            .then(|| roles.take_parameter(&format!("{stem}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(weight, bias, DataType::Float32)?)
    };
    let projector = IndexedPatchProjector {
        scale,
        epsilon,
        group: area,
        merge,
        project: [affine(&first, text, vision)?, affine(&second, text, text)?],
        activation,
        dtype,
    };
    let graph = projector.build(options.graph_limits).context(
        "build the Mistral Large 4 visual projector; verify the original patch-merger geometry",
    )?;
    let (artifact, weights) = bind_component(
        "mistral_large4_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMistralLarge4Projector {
        graph: artifact.into_parts().0,
        weights,
        layout,
        dtype,
        vision_feature_layer,
    })
}
