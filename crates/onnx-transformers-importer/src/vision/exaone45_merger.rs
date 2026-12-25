use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::grid_rotary_vision::{AxialRmsNorm, patch_merger::AxialPatchMerger},
    nn::Linear,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("exaone4_5")
    .with_explicit_component("import_exaone45_merger_checkpoint");
const PREFIX: &str = "model.visual.merger.";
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
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    out_hidden_size: NonZeroUsize,
    spatial_merge_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedExaone45Merger {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub spatial_merge_size: NonZeroUsize,
}

/// Import only the original EXAONE 4.5 parent checkpoint's vision merger.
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
    let config: Config =
        serde_json::from_slice(&read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?)
            .context("read the original EXAONE 4.5 parent and vision configuration")?;
    let v = config.vision_config;
    ensure!(
        config.model_type == "exaone4_5"
            && v.model_type == "exaone4_5_vision"
            && config.architectures.as_deref().is_none_or(|a| {
                a == ["Exaone4_5_ForConditionalGeneration"] || a == ["Exaone4_5_Model"]
            }),
        "EXAONE 4.5 merger requires the original EXAONE 4.5 multimodal parent and vision config"
    );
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
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        config.dtype.as_deref(),
        config.torch_dtype.as_deref(),
    )?);
    let source = if directory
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
        let keys = REQUIRED.map(|key| format!("{PREFIX}{key}"));
        index.open_selected(directory, keys.iter().map(String::as_str), admission.clone())
            .context("open EXAONE 4.5 merger weights; restore the original merger shard named in the index")?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let mut roles = Roles::in_namespace(&source, PREFIX, "ln_q.weight", dtype)?;
    let dtype = roles.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "EXAONE 4.5 merger storage {dtype:?} is unsupported; use the original BFloat16 or Float32 weights"
    );
    let norm = AxialRmsNorm {
        weight: roles.take_parameter("ln_q.weight", &[hidden])?,
        epsilon: 1e-6,
    };
    let mut linear = |stem, out, inp| -> Result<_> {
        Ok(Linear::new(
            roles.take_parameter(&format!("{stem}.weight"), &[out, inp])?,
            Some(roles.take_parameter(&format!("{stem}.bias"), &[out])?),
            DataType::Float32,
        )?)
    };
    let merger = AxialPatchMerger {
        hidden,
        group,
        dtype,
        norm,
        input: linear("mlp.0", wide, wide)?,
        output: linear("mlp.2", output, wide)?,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected EXAONE 4.5 merger tensor {:?}; restore the original merger weights",
        roles.source.keys().next(),
    );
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
        dtype,
        spatial_merge_size: v.spatial_merge_size,
    })
}
