mod absolute;
pub(crate) mod bert;
pub(crate) mod distilbert;
mod masked_lm;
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncoderTask {
    Features,
    MaskedLanguage,
}

impl EncoderTask {
    fn validate_checkpoint(self, has_masked_lm_head: bool, architecture: &str) -> Result<()> {
        ensure!(
            self != Self::MaskedLanguage || has_masked_lm_head,
            "{architecture} is not declared as a masked-language checkpoint; use the ForMaskedLM architecture or request feature extraction instead"
        );
        Ok(())
    }
}

/// Build a batch-one feature encoder, without a classifier, pooler, or language-model head.
/// The request supplies `input_ids`, `attention_mask`, and `token_type_ids` when used by the
/// model. Position IDs follow the source profile. The graph and store retain original SafeTensors mappings.
pub fn import_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(directory, admission, options, EncoderTask::Features)
}

/// Build a batch-one masked-language model that emits logits for every input token.
/// The request uses the checkpoint's normal encoder ports; insert mask tokens in `input_ids`.
pub fn import_masked_lm_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(directory, admission, options, EncoderTask::MaskedLanguage)
}

fn import_encoder_task(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    task: EncoderTask,
) -> Result<ImportedEncoderCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let profile = registry::encoder(&identity.model_type).with_context(|| {
        format!(
            "model_type {:?} is not a supported feature encoder; supply a documented encoder checkpoint",
            identity.model_type
        )
    })?;
    let resolve = (profile.prepare)(&bytes, task)
        .with_context(|| format!("resolve encoder config in {}", directory.display()))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "encoder checkpoint exceeds the 16384-tensor limit; select a supported encoder"
    );
    let (definition, positions) = resolve(&source)?;
    let module = NonCausalEncoder::new(definition, options.graph_limits.max_inline_bytes)
        .context("construct the Mobius encoder; verify source weights and graph limits")?;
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
        .context("build the encoder task; verify original tensor roles and geometry")?;
    let (graph, weights) = bind_graph_keyed_weights(
        model.graph,
        &source.keyed_files(),
        Some(admission),
        &Default::default(),
    )
    .context("bind encoder initializers to the original SafeTensors mappings")?;
    model.graph = graph;
    Ok(ImportedEncoderCheckpoint { model, weights })
}
