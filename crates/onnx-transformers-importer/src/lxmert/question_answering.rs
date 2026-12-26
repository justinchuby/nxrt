use super::{encoder::EncoderConfig, layer_norm, linear, read_config};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::coupled_region_encoder::NormalizedReadout, nn::Activation};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct AnswerConfig {
    num_qa_labels: Option<NonZeroUsize>,
}

pub struct ImportedLxmertQuestionAnswering {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub visual_feat_dim: usize,
    pub visual_pos_dim: usize,
}

/// Import an original Float32 LXMERT checkpoint with its supervised QA head.
/// Inputs are the same as the base encoder; `question_answering_score` is
/// a `[batch, num_qa_labels]` Float32 tensor of unnormalized scores.
pub fn import_lxmert_qa_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLxmertQuestionAnswering> {
    let (common, bytes) = read_config(directory)?;
    ensure!(
        matches!(common.architectures.as_deref(), Some([name]) if name == "LxmertForQuestionAnswering"),
        "LXMERT QA import requires architectures=[\"LxmertForQuestionAnswering\"]; supply the supervised QA checkpoint"
    );
    let config: EncoderConfig = serde_json::from_slice(&bytes)
        .context("read the LXMERT language and cross-attention geometry")?;
    let answer: AnswerConfig =
        serde_json::from_slice(&bytes).context("read the LXMERT answer label count")?;
    let (hidden, visual_feat_dim, visual_pos_dim) = common.geometry();
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let encoder = config.bind(&common, &source)?;
    let head = bind_answer(
        &source,
        hidden,
        answer.num_qa_labels.map_or(9500, NonZeroUsize::get),
    )?;
    let graph = encoder
        .build_answer_scores(&head, options.graph_limits)
        .context("build the LXMERT visual QA graph")?;
    let (artifact, weights) = bind_component(
        "lxmert_qa",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let positions = config.positions();
    Ok(ImportedLxmertQuestionAnswering {
        graph: artifact.into_parts().0,
        weights,
        visual_feat_dim,
        visual_pos_dim,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |n| n.get().min(positions)),
    })
}

pub(super) fn bind_answer(
    source: &AdmittedSafeTensors,
    hidden: usize,
    labels: usize,
) -> Result<NormalizedReadout> {
    let wide = hidden
        .checked_mul(2)
        .filter(|&n| i64::try_from(n).is_ok())
        .with_context(|| format!("twice LXMERT hidden_size={hidden} must fit ONNX Int64"))?;
    ensure!(
        labels > 0 && i64::try_from(labels).is_ok(),
        "LXMERT num_qa_labels={labels} must be a positive ONNX Int64 dimension"
    );
    let mut roles = Roles::in_namespace(
        source,
        "answer_head.",
        "logit_fc.0.weight",
        Some(DataType::Float32),
    )?;
    let readout = NormalizedReadout {
        hidden: linear(&mut roles, "logit_fc.0", wide, hidden)?,
        activation: Activation::GeluErf,
        norm: layer_norm(&mut roles, "logit_fc.2", wide)?,
        output: linear(&mut roles, "logit_fc.3", labels, wide)?,
    };
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!("unexpected LXMERT answer tensor {role:?}; restore the original answer head");
    }
    Ok(readout)
}
