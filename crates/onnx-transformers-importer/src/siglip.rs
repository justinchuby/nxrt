use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component,
    encoder::siglip_text,
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
    score_parameter,
    vision::{siglip_vision, siglip2_vision},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::clip::contrastive::{self, BiasedVisionTower};
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("siglip")
    .with_vision(siglip_vision::prepare)
    .with_explicit_component("import_siglip_checkpoint");
pub(crate) const SIGLIP2: FamilyRegistration =
    FamilyRegistration::new("siglip2").with_explicit_component("import_siglip_checkpoint");

/// Vision inputs of the paired graph; the text input contract is shared.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SiglipVisionInput {
    FixedGrid {
        image_size: usize,
    },
    PackedPatches {
        patch_size: usize,
        position_grid_side: usize,
    },
}

pub struct ImportedSiglip {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub vision_input: SiglipVisionInput,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: usize,
}

enum VisionProfile {
    FixedGrid(siglip_vision::VisionProfile),
    PackedPatches(siglip2_vision::Profile),
}

/// Import joint SigLIP or SigLIP2 retrieval from one local paired checkpoint.
///
/// `input_ids` and binary `attention_mask` are Int64 `[batch, sequence]`;
/// fixed-grid RGB `pixel_values` are Float32 `[images, 3, size, size]`.
/// For SigLIP2, supply normalized Float32 packed patches as `pixel_values`
/// with Int64 `pixel_attention_mask` and `spatial_shapes`, as in the NaFlex
/// vision importer.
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
    let vision = match identity.model_type.as_str() {
        "siglip" => VisionProfile::FixedGrid(siglip_vision::VisionProfile::read(&bytes)?.0),
        "siglip2" => VisionProfile::PackedPatches(siglip2_vision::Profile::read(&bytes)?),
        model => anyhow::bail!(
            "joint SigLIP requires model_type=\"siglip\" or \"siglip2\" with both towers; got {model:?}, use the matching standalone importer"
        ),
    };
    let (text, paired) = siglip_text::Profile::read(&bytes)?;
    let (has_pooler, feature_importer) = match &vision {
        VisionProfile::FixedGrid(profile) => {
            (profile.has_pooler(), "import_siglip_vision_checkpoint")
        }
        VisionProfile::PackedPatches(profile) => {
            (profile.has_pooler(), "import_siglip2_vision_checkpoint")
        }
    };
    ensure!(
        has_pooler,
        "joint SigLIP requires the learned vision pooler; enable vision_use_head on the original paired checkpoint or use {feature_importer} for unpooled features"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let scale = score_parameter(&source, "SigLIP", "logit_scale", &[1])?;
    let bias = score_parameter(&source, "SigLIP", "logit_bias", &[1])?;
    let (sequence, stack, projection) = text.bind(&source, paired)?;
    let build = |tower: BiasedVisionTower<'_>| {
        contrastive::build_biased(
            &sequence,
            &stack,
            &projection,
            tower,
            &scale,
            &bias,
            options.graph_limits,
        )
        .context(
            "build joint SigLIP scoring; check original tower geometry and logit scale and bias",
        )
    };
    let (graph, vision_input) = match vision {
        VisionProfile::FixedGrid(profile) => {
            let tower = profile.bind(&source, paired)?;
            (
                build(BiasedVisionTower::FixedGrid(&tower))?,
                SiglipVisionInput::FixedGrid {
                    image_size: profile.image_size(),
                },
            )
        }
        VisionProfile::PackedPatches(profile) => {
            let tower = profile.bind(&source)?;
            (
                build(BiasedVisionTower::PackedPatches(&tower))?,
                SiglipVisionInput::PackedPatches {
                    patch_size: profile.patch_size(),
                    position_grid_side: profile.position_grid_side(),
                },
            )
        }
    };
    let (component, weights) = bind_component(
        &identity.model_type,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglip {
        graph: component.into_parts().0,
        weights,
        vision_input,
        max_sequence_length: text.context_length(options),
        vocab_size: text.vocab(),
        projected_width: text.projected_width,
    })
}
