//! Source binding for LiLT's paired text and layout embeddings.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::document_embeddings::DocumentEmbeddings,
    nn::{LayerNorm, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("lilt").with_explicit_component("import_lilt_embeddings_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    vocab_size: NonZeroUsize,
    hidden_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    type_vocab_size: NonZeroUsize,
    channel_shrink_ratio: Option<NonZeroUsize>,
    max_2d_position_embeddings: Option<NonZeroUsize>,
    pad_token_id: Option<usize>,
    layer_norm_eps: Option<f32>,
    position_embedding_type: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedLiltEmbeddings {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
}

/// Import LiLT's embedding stage from a base or task checkpoint.
/// Feed Int64 `input_ids`, `token_type_ids`, and `[batch,sequence,4]` `bbox`
/// rows in left/top/right/bottom order. IDs and box coordinates must be
/// nonnegative table indices, with left <= right and top <= bottom.
pub fn import_lilt_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLiltEmbeddings> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "lilt",
        "LiLT embeddings require the original lilt checkpoint config"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read LiLT text and layout embedding geometry")?;
    ensure!(cfg.architectures.as_deref().is_none_or(|a| matches!(a, [name] if matches!(name.as_str(),
        "LiltModel" | "LiltForSequenceClassification" | "LiltForTokenClassification" | "LiltForQuestionAnswering")))
        && cfg.position_embedding_type.as_deref().is_none_or(|t| t == "absolute"),
        "LiLT embeddings require an original LiLT architecture with absolute positions");
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "LiLT embeddings require original Float32 checkpoint storage"
    );
    let pad = cfg.pad_token_id.unwrap_or(0);
    let context = pad
        .checked_add(1)
        .and_then(|n| cfg.max_position_embeddings.get().checked_sub(n))
        .filter(|&n| n > 0 && pad < cfg.vocab_size.get() && i64::try_from(pad).is_ok())
        .context(
            "LiLT padding ID must be inside the vocabulary and leave nonpadding position rows",
        )?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = cfg
        .bind(&source, pad)?
        .build(options.graph_limits)
        .context("build the LiLT text and layout embeddings")?;
    let (artifact, weights) = bind_component(
        "lilt_embeddings",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLiltEmbeddings {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length: options
            .context_limit
            .map_or(context, |n| n.get().min(context)),
    })
}

impl Config {
    fn bind(&self, source: &AdmittedSafeTensors, pad: usize) -> Result<DocumentEmbeddings> {
        let hidden = self.hidden_size.get();
        let shrink = self.channel_shrink_ratio.map_or(4, NonZeroUsize::get);
        let width = hidden / shrink;
        ensure!(
            hidden.is_multiple_of(6) && hidden.is_multiple_of(shrink) && width > 0,
            "LiLT hidden_size {hidden} must be divisible by six and channel_shrink_ratio {shrink}"
        );
        const WORDS: &str = "embeddings.word_embeddings.weight";
        let bare = source.tensors().any(|(key, _)| key == WORDS);
        let wrapped = source
            .tensors()
            .any(|(key, _)| key == "lilt.embeddings.word_embeddings.weight");
        ensure!(
            bare != wrapped,
            "LiLT needs exactly one original embedding namespace, bare or under lilt."
        );
        let mut roles = Roles::in_namespace(
            source,
            if bare { "" } else { "lilt." },
            WORDS,
            Some(DataType::Float32),
        )?;
        let positions = self.max_position_embeddings.get();
        let spatial = self
            .max_2d_position_embeddings
            .map_or(1024, NonZeroUsize::get);
        let epsilon = self.layer_norm_eps.unwrap_or(1e-12);
        let norm = |r: &mut Roles<'_>, name, width| {
            Ok::<_, anyhow::Error>(LayerNorm::new(
                r.take_parameter(&format!("{name}.weight"), &[width])?,
                Some(r.take_parameter(&format!("{name}.bias"), &[width])?),
                epsilon,
                DataType::Float32,
            )?)
        };
        let mut field = |axis| {
            roles.take_parameter(
                &format!("layout_embeddings.{axis}_position_embeddings.weight"),
                &[spatial, hidden / 6],
            )
        };
        let box_fields = [field("x")?, field("y")?, field("h")?, field("w")?];
        let model = DocumentEmbeddings {
            words: roles.take_parameter(WORDS, &[self.vocab_size.get(), hidden])?,
            text_positions: roles.take_parameter(
                "embeddings.position_embeddings.weight",
                &[positions, hidden],
            )?,
            segments: roles.take_parameter(
                "embeddings.token_type_embeddings.weight",
                &[self.type_vocab_size.get(), hidden],
            )?,
            box_positions: roles.take_parameter(
                "layout_embeddings.box_position_embeddings.weight",
                &[positions, width],
            )?,
            box_fields,
            box_projection: Linear::new(
                roles.take_parameter(
                    "layout_embeddings.box_linear_embeddings.weight",
                    &[width, hidden],
                )?,
                Some(
                    roles
                        .take_parameter("layout_embeddings.box_linear_embeddings.bias", &[width])?,
                ),
                DataType::Float32,
            )?,
            text_norm: norm(&mut roles, "embeddings.LayerNorm", hidden)?,
            box_norm: norm(&mut roles, "layout_embeddings.LayerNorm", width)?,
            padding_id: pad as i64,
        };
        roles.omit_position_ids(source, "embeddings.position_ids", positions)?;
        ensure!(
            !roles
                .source
                .keys()
                .any(|key| key.starts_with("embeddings.") || key.starts_with("layout_embeddings.")),
            "unexpected LiLT embedding tensor; restore the original text and layout weights"
        );
        Ok(model)
    }
}
