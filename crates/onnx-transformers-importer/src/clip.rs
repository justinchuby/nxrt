use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component, encoder::clip_text,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity, score_parameter, vision::clip_vision,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::clip::contrastive;
use std::{path::Path, sync::Arc};

const LOGIT_SCALE: &str = "logit_scale";

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("clip")
    .with_vision(clip_vision::prepare)
    .with_explicit_component("import_clip_checkpoint");

pub struct ImportedClip {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: usize,
}

/// Import joint CLIP retrieval from one local paired checkpoint.
///
/// The graph accepts normalized Float32 RGB `pixel_values` and Int64 text
/// `input_ids` and binary `attention_mask`. Their batch sizes need not match. Outputs
/// are `logits_per_image`, `logits_per_text`, `text_embeds`, and `image_embeds`,
/// in that order. Both embeddings are L2-normalized. Unlike the independent
/// tower APIs this graph applies the original learned similarity scale.
pub fn import_clip_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedClip> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "clip",
        "joint CLIP scoring requires model_type=\"clip\" with both towers; use the standalone text or vision importer for {:?}",
        identity.model_type,
    );
    let text = clip_text::Profile::read(&bytes)?;
    let vision = clip_vision::TowerProfile::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (sequence, encoder, projection) = text.bind(&source)?;
    let projection = projection.as_ref().context(
        "joint CLIP requires original text_projection.weight; restore the paired checkpoint",
    )?;
    let projected_width = text
        .projected_width
        .context("joint CLIP requires positive projection_dim; restore the original config")?;
    let tower = vision.bind(&source)?;
    let scale = score_parameter(&source, "CLIP", LOGIT_SCALE, &[])?;
    let graph = contrastive::build(
        &sequence,
        &encoder,
        text.pool(),
        projection,
        &tower,
        &scale,
        options.graph_limits,
    )
    .context("build joint CLIP scoring; check original tower geometry and logit scale")?;
    let (component, weights) = bind_component(
        "clip",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedClip {
        graph: component.into_parts().0,
        weights,
        image_size: vision.image_size(),
        max_sequence_length: options
            .context_limit
            .map_or(text.positions(), |limit| limit.get().min(text.positions())),
        vocab_size: text.vocab(),
        projected_width,
    })
}
