//! MiniMax M3 vision projector bindings for canonical and released checkpoints.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::patch_merge_projector::PatchMergeProjector, nn::Linear};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const MODEL: &str = "minimax_m3_vl";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(MODEL)
    .with_explicit_component("import_minimax_m3_projector_checkpoint");

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    text_config: Text,
    projector_hidden_size: Option<usize>,
    projector_hidden_act: Option<String>,
    multimodal_projector_bias: Option<bool>,
    img_token_compression_config: Option<Compression>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<LegacyMap>,
}

#[derive(Deserialize)]
struct Vision {
    hidden_size: usize,
    spatial_merge_size: Option<usize>,
    img_token_compression_config: Option<Compression>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyMap {
    #[serde(rename = "AutoConfig")]
    config: String,
}

#[derive(Deserialize)]
struct Compression {
    image_token_compression_method: String,
    spatial_merge_size: usize,
}

impl Config {
    fn group(&self) -> Result<NonZeroUsize> {
        ensure!(self.model_type == MODEL && self.architectures.as_deref().is_none_or(|a| {
            matches!(a, [name] if name == "MiniMaxM3VLModel" || name == "MiniMaxM3SparseForConditionalGeneration")
        }), "expected an original MiniMax M3 vision-language config, got {:?} {:?}; restore the released checkpoint", self.model_type, self.architectures);
        ensure!(
            self.auto_map
                .as_ref()
                .is_none_or(|map| map.config == "configuration_minimax_m3_vl.MiniMaxM3VLConfig"),
            "unexpected MiniMax M3 auto_map; supply the original published or built-in config"
        );
        ensure!(
            self.projector_hidden_act
                .as_deref()
                .is_none_or(|act| act == "gelu")
                && self.multimodal_projector_bias != Some(false),
            "MiniMax M3 projector requires its original biased GELU projections"
        );
        let compressions = [
            self.img_token_compression_config.as_ref(),
            self.vision_config.img_token_compression_config.as_ref(),
        ];
        let mut side = self.vision_config.spatial_merge_size;
        for compression in compressions.into_iter().flatten() {
            ensure!(
                compression.image_token_compression_method == "patch_merge"
                    && side.is_none_or(|s| s == compression.spatial_merge_size),
                "MiniMax M3 projector requires consistent patch_merge dimensions; restore the original compression config"
            );
            side = Some(compression.spatial_merge_size);
        }
        side.unwrap_or(2)
            .checked_pow(2)
            .and_then(NonZeroUsize::new)
            .context("MiniMax M3 spatial_merge_size must be positive with a representable square")
    }
}

pub struct ImportedMiniMaxM3Projector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub patches_per_output: NonZeroUsize,
    pub dtype: DataType,
}

/// Import only the projector from an original MiniMax M3 parent checkpoint.
/// Feed nonempty `image_features` in merge-block order and the returned dtype.
/// Each group of `patches_per_output` consecutive rows yields one projected row.
pub fn import_minimax_m3_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMiniMaxM3Projector> {
    ensure!(
        options.context_limit.is_none(),
        "MiniMax M3 projector does not take a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let config: Config =
        serde_json::from_slice(&bytes).context("read the original MiniMax M3 projector config")?;
    let group = config.group()?;
    let vision = config.vision_config.hidden_size;
    let text = config.text_config.hidden_size;
    let hidden = config.projector_hidden_size.unwrap_or(6144);
    ensure!(
        [vision, text, hidden]
            .into_iter()
            .all(|n| n > 0 && i64::try_from(n).is_ok()),
        "MiniMax M3 projector widths must be positive Int64 extents; got vision={vision}, text={text}, projector={hidden}"
    );
    let merged = text.checked_mul(group.get()).filter(|&n| i64::try_from(n).is_ok())
        .context("MiniMax M3 merged width exceeds ONNX Int64; restore the original text and merge dimensions")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let ns = |prefix: &str| format!("{prefix}multi_modal_projector.");
    let mut candidates = ["", "model."].into_iter().filter(|p| {
        let key = format!("{}linear_1.weight", ns(p));
        source.tensors().any(|(name, _)| name == key)
    });
    let (Some(prefix), None) = (candidates.next(), candidates.next()) else {
        anyhow::bail!(
            "MiniMax M3 requires exactly one original multi_modal_projector.linear_1.weight namespace"
        );
    };
    let patch = ns(prefix);
    let legacy = format!("{prefix}patch_merge_mlp.");
    let canonical_key = format!("{patch}merge_linear_1.weight");
    let legacy_key = format!("{legacy}linear_1.weight");
    let present = |key: &str| source.tensors().any(|(name, _)| name == key);
    let (merge, stems) = match (present(&canonical_key), present(&legacy_key)) {
        (true, false) => (&patch, ["merge_linear_1", "merge_linear_2"]),
        (false, true) => (&legacy, ["linear_1", "linear_2"]),
        _ => anyhow::bail!(
            "MiniMax M3 requires exactly one original merge stage ({canonical_key} or {legacy_key}); restore one checkpoint layout"
        ),
    };
    let declared = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let mut roles = Roles::new(&source, &format!("{patch}linear_1.weight"), declared)?;
    roles
        .source
        .retain(|name, _| name.starts_with(&patch) || name.starts_with(&legacy));
    let dtype = roles.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "MiniMax M3 projector supports original Float32 or BFloat16 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    let mut projection = |stem: String, out, inp| -> Result<Linear> {
        let weight = roles.take_parameter(&format!("{stem}.weight"), &[out, inp])?;
        let bias = roles.take_parameter(&format!("{stem}.bias"), &[out])?;
        Ok(Linear::new(weight, Some(bias), DataType::Float32)?)
    };
    let projector = PatchMergeProjector {
        patch: [
            projection(format!("{patch}linear_1"), hidden, vision)?,
            projection(format!("{patch}linear_2"), text, hidden)?,
        ],
        merged: [
            projection(format!("{merge}{}", stems[0]), hidden, merged)?,
            projection(format!("{merge}{}", stems[1]), text, hidden)?,
        ],
        group,
        dtype,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected MiniMax M3 projector tensor {:?}; restore the original projection layout",
        roles.source.keys().next()
    );
    let graph = projector.build(options.graph_limits).context(
        "build the MiniMax M3 two-stage patch projector; check the original projection geometry",
    )?;
    let (artifact, weights) = bind_component(
        "minimax_m3_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMiniMaxM3Projector {
        graph: artifact.into_parts().0,
        weights,
        patches_per_output: group,
        dtype,
    })
}
