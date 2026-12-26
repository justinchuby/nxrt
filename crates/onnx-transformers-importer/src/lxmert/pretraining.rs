use super::{
    encoder::EncoderConfig, layer_norm, linear, question_answering::bind_answer, read_config,
};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::coupled_region_encoder::NormalizedReadout, nn::Linear};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct PretrainingConfig {
    tie_word_embeddings: Option<bool>,
    task_qa: Option<bool>,
    num_qa_labels: Option<NonZeroUsize>,
}

pub struct ImportedLxmertPretraining {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub visual_feat_dim: usize,
    pub visual_pos_dim: usize,
}

/// Import original Float32 LXMERT pretraining inference outputs without the training losses.
/// Inputs are the same as the base encoder. If `task_qa=false`, the answer port
/// is the source model's scalar placeholder, not an answer-label tensor.
pub fn import_lxmert_pretraining_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLxmertPretraining> {
    let (common, bytes) = read_config(directory)?;
    ensure!(
        matches!(common.architectures.as_deref(), Some([name]) if name == "LxmertForPreTraining"),
        "LXMERT pretraining import requires architectures=[\"LxmertForPreTraining\"]; supply the original pretraining checkpoint"
    );
    let config: EncoderConfig = serde_json::from_slice(&bytes)
        .context("read the LXMERT language and cross-attention geometry")?;
    let tasks: PretrainingConfig =
        serde_json::from_slice(&bytes).context("read the LXMERT pretraining head configuration")?;
    let (hidden, visual_feat_dim, visual_pos_dim) = common.geometry();
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let encoder = config.bind(&common, &source)?;
    let dtype = Some(DataType::Float32);
    let mut roles =
        Roles::in_namespace(&source, "cls.", "predictions.transform.dense.weight", dtype)?;
    let vocab = config.vocab();
    let decoder = if tasks.tie_word_embeddings.unwrap_or(true) {
        validate_alias(
            &mut roles,
            &source,
            "predictions.decoder.weight",
            &encoder.words.binding().name,
            &[vocab, hidden],
        )?;
        encoder.words.clone()
    } else {
        roles.take_parameter("predictions.decoder.weight", &[vocab, hidden])?
    };
    validate_alias(
        &mut roles,
        &source,
        "predictions.decoder.bias",
        "cls.predictions.bias",
        &[vocab],
    )?;
    let prediction = NormalizedReadout {
        hidden: linear(&mut roles, "predictions.transform.dense", hidden, hidden)?,
        activation: config.activation()?,
        norm: layer_norm(&mut roles, "predictions.transform.LayerNorm", hidden)?,
        output: Linear::new(
            decoder,
            Some(roles.take_parameter("predictions.bias", &[vocab])?),
            DataType::Float32,
        )?,
    };
    let relationship = linear(&mut roles, "seq_relationship", 2, hidden)?;
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected LXMERT cls tensor {role:?}; restore the original pretraining heads"
        );
    }
    let answer = if tasks.task_qa.unwrap_or(true) {
        Some(bind_answer(
            &source,
            hidden,
            tasks.num_qa_labels.map_or(9500, NonZeroUsize::get),
        )?)
    } else {
        None
    };
    let graph = encoder
        .build_pretraining_scores(
            &prediction,
            &relationship,
            answer.as_ref(),
            options.graph_limits,
        )
        .context("build the LXMERT pretraining inference readouts")?;
    let (artifact, weights) = bind_component(
        "lxmert_pretraining",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let positions = config.positions();
    Ok(ImportedLxmertPretraining {
        graph: artifact.into_parts().0,
        weights,
        visual_feat_dim,
        visual_pos_dim,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |n| n.get().min(positions)),
    })
}

fn validate_alias(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    role: &str,
    canonical: &str,
    shape: &[usize],
) -> Result<()> {
    if roles.source.contains_key(role) {
        let alias = roles.take_parameter(role, shape)?;
        let key = &alias.binding().name;
        let bytes = |name| {
            source.tensor_bytes(name).with_context(|| format!("missing LXMERT checkpoint bytes for {name:?}; restore the original tied tensors"))
        };
        ensure!(
            bytes(key)? == bytes(canonical)?,
            "LXMERT tied tensor {key:?} differs from {canonical:?}; restore the original checkpoint alias"
        );
    }
    Ok(())
}
