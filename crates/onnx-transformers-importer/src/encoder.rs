mod absolute;
pub(crate) mod bert;
pub(crate) mod distilbert;
pub(crate) mod roberta;

use crate::{
    CONFIG, ImportOptions, open_checkpoint_weights, read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_loader::{AdmittedSafeTensors, WeightStore, bind_graph_keyed_weights};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::encoder::{
    BuiltEncoderModel, EncoderDefinition, EncoderPositions, EncoderRequestPorts, NonCausalEncoder,
};
use std::{path::Path, sync::Arc};

pub(crate) type PreparedEncoder =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<(EncoderDefinition, EncoderPositions)>>;

pub struct ImportedEncoderCheckpoint {
    pub model: BuiltEncoderModel,
    pub weights: Arc<WeightStore>,
}

/// Build a batch-one feature encoder, without a classifier, pooler, or language-model head.
/// The request supplies `input_ids`, `attention_mask`, and `token_type_ids` when used by the
/// model. Position IDs follow the source profile. The graph and store retain original SafeTensors mappings.
pub fn import_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let profile = registry::encoder(&identity.model_type).with_context(|| {
        format!(
            "model_type {:?} is not a supported feature encoder; supply a documented encoder checkpoint",
            identity.model_type
        )
    })?;
    let resolve = (profile.prepare)(&bytes)
        .with_context(|| format!("resolve encoder config in {}", directory.display()))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "encoder checkpoint exceeds the 16384-tensor limit; select a supported encoder"
    );
    let (definition, positions) = resolve(&source)?;
    let module = NonCausalEncoder::new(definition, options.graph_limits.max_inline_bytes)
        .context("construct the Mobius feature encoder; verify source weights and graph limits")?;
    let mut model = module
        .build_with_token_ports(
            EncoderRequestPorts {
                attention_mask: profile.attention_mask,
                token_type_ids: profile.token_type_ids,
                positions,
            },
            options.context_limit,
            options.graph_limits,
        )
        .context("build the feature encoder; verify original tensor roles and geometry")?;
    let (graph, weights) = bind_graph_keyed_weights(
        model.graph,
        &source.keyed_files(),
        Some(admission),
        &Default::default(),
    )
    .context("bind feature encoder initializers to the original SafeTensors mappings")?;
    model.graph = graph;
    Ok(ImportedEncoderCheckpoint { model, weights })
}
