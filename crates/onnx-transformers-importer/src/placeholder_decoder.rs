use crate::{
    ComponentArtifact, DecoderDefinition, ImportOptions, ImportedCheckpoint, TaskOptions,
    bind_component, build_dense,
};
use anyhow::{Context, Result};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{builder::Parameter, models::embedding::build_placeholder_embeddings};
use std::sync::Arc;

pub(crate) fn bind_placeholder_decoder(
    definition: DecoderDefinition,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    token: i64,
    feature_dtype: DataType,
) -> Result<(Graph, Arc<WeightStore>, ImportedCheckpoint)> {
    bind_placeholder_decoder_with(definition, source, admission, options, |table| {
        Ok(build_placeholder_embeddings(
            table,
            token,
            feature_dtype,
            options.graph_limits,
        )?)
    })
}

pub(crate) fn bind_placeholder_decoder_with(
    definition: DecoderDefinition,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    build_embeddings: impl FnOnce(Parameter) -> Result<ComponentArtifact>,
) -> Result<(Graph, Arc<WeightStore>, ImportedCheckpoint)> {
    let embedding = definition
        .model
        .tensors
        .get(&definition.model.weights.embedding)
        .cloned()
        .context("text token embedding lost its original initializer binding")?;
    let embeddings = build_embeddings(Parameter::new(embedding))?;
    let (embeddings, embedding_weights) = bind_component(
        "placeholder_text_embeddings",
        embeddings,
        source,
        admission.clone(),
    )?;
    let mut model = build_dense(
        definition,
        TaskOptions {
            context_limit: options.context_limit,
            ..TaskOptions::default()
        }
        .with_inputs_embeds(),
        options.graph_limits,
    )?;
    let (artifact, weights) = bind_component(
        "placeholder_text_decoder",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = artifact.into_parts();
    Ok((
        embeddings.into_parts().0,
        embedding_weights,
        ImportedCheckpoint { model, weights },
    ))
}
