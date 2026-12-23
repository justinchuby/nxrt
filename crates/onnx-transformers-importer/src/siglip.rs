use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component, encoder::siglip_text,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity, score_parameter, vision::siglip_vision,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::clip::contrastive;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("siglip")
    .with_vision(siglip_vision::prepare)
    .with_explicit_component("import_siglip_checkpoint");

pub struct ImportedSiglip {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: usize,
}

/// Import joint SigLIP retrieval from one local paired checkpoint.
///
/// `input_ids` and binary `attention_mask` are Int64 `[batch, sequence]`;
/// normalized RGB `pixel_values` are Float32 `[images, 3, size, size]`.
/// The graph returns `logits_per_image`, `logits_per_text`, `text_embeds`,
/// and `image_embeds`. It uses the learned scale and bias, without sigmoid
/// or training loss. The text and image counts are independent.
pub fn import_siglip_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSiglip> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "siglip",
        "joint SigLIP requires model_type=\"siglip\" with both towers; got {:?}, use the matching standalone importer",
        identity.model_type,
    );
    let (text, paired) = siglip_text::Profile::read(&bytes)?;
    let (vision, _) = siglip_vision::VisionProfile::read(&bytes)?;
    ensure!(
        vision.has_pooler(),
        "joint SigLIP requires the learned vision pooler; restore the original SiglipModel with vision_use_head enabled or use import_siglip_vision_checkpoint for unpooled features"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let scale = score_parameter(&source, "SigLIP", "logit_scale", &[1])?;
    let bias = score_parameter(&source, "SigLIP", "logit_bias", &[1])?;
    let (sequence, stack, projection) = text.bind(&source, paired)?;
    let tower = vision.bind(&source, paired)?;
    let graph = contrastive::build_biased(
        &sequence,
        &stack,
        &projection,
        &tower,
        &scale,
        &bias,
        options.graph_limits,
    )
    .context(
        "build joint SigLIP scoring; check original tower geometry and logit scale and bias",
    )?;
    let (component, weights) = bind_component(
        "siglip",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglip {
        graph: component.into_parts().0,
        weights,
        image_size: vision.image_size(),
        max_sequence_length: text.context_length(options),
        vocab_size: text.vocab(),
        projected_width: text.projected_width,
    })
}
