//! LXMERT checkpoint admission and original region embedding bindings.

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
    models::region_embeddings::RegionEmbeddings,
    nn::{LayerNorm, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod encoder;
mod pretraining;
mod question_answering;
pub use encoder::{ImportedLxmertEncoder, import_lxmert_encoder_checkpoint};
pub use pretraining::{ImportedLxmertPretraining, import_lxmert_pretraining_checkpoint};
pub use question_answering::{ImportedLxmertQuestionAnswering, import_lxmert_qa_checkpoint};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("lxmert").with_explicit_component("import_lxmert_encoder_checkpoint");

const FEATURE_WEIGHT: &str = "encoder.visn_fc.visn_fc.weight";

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    hidden_size: Option<NonZeroUsize>,
    visual_feat_dim: Option<NonZeroUsize>,
    visual_pos_dim: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedLxmertRegionEmbeddings {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub visual_feat_dim: usize,
    pub visual_pos_dim: usize,
}

/// Import LXMERT's appearance and box embeddings from an original Float32 checkpoint.
/// Feed precomputed Float32 `visual_feats` and `visual_pos` with matching batch and region axes.
pub fn import_lxmert_region_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLxmertRegionEmbeddings> {
    ensure!(
        options.context_limit.is_none(),
        "LXMERT region embeddings have no text context_limit; omit that option"
    );
    let (cfg, _) = read_config(directory)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = region_roles(&source)?;
    let (hidden, features, boxes) = cfg.geometry();
    let graph = bind_embeddings(&mut roles, hidden, features, boxes)?
        .build(options.graph_limits)
        .context("build the LXMERT appearance and box projections")?;
    let (artifact, weights) = bind_component(
        "lxmert_region_embeddings",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLxmertRegionEmbeddings {
        graph: artifact.into_parts().0,
        weights,
        visual_feat_dim: features,
        visual_pos_dim: boxes,
    })
}

fn read_config(directory: &Path) -> Result<(Config, Vec<u8>)> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "lxmert",
        "LXMERT import requires an original lxmert checkpoint"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read the LXMERT visual embedding geometry")?;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if matches!(name.as_str(),
        "LxmertModel" | "LxmertForPreTraining" | "LxmertForQuestionAnswering"))),
        "LXMERT region import does not support architectures={:?}; supply an original base, pretraining, or QA checkpoint",
        cfg.architectures
    );
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "LXMERT import does not support {dtype:?}; supply original Float32 tensors"
    );
    let (hidden, features, boxes) = cfg.geometry();
    ensure!(
        [hidden, features, boxes]
            .into_iter()
            .all(|n| i64::try_from(n).is_ok()),
        "LXMERT hidden_size={hidden}, visual_feat_dim={features}, and visual_pos_dim={boxes} must fit ONNX Int64"
    );
    Ok((cfg, bytes))
}

impl Config {
    fn geometry(&self) -> (usize, usize, usize) {
        (
            self.hidden_size.map_or(768, NonZeroUsize::get),
            self.visual_feat_dim.map_or(2048, NonZeroUsize::get),
            self.visual_pos_dim.map_or(4, NonZeroUsize::get),
        )
    }
}

fn region_roles(source: &AdmittedSafeTensors) -> Result<Roles<'_>> {
    let bare = source.tensors().any(|(key, _)| key == FEATURE_WEIGHT);
    let wrapped = source
        .tensors()
        .any(|(key, _)| key == "lxmert.encoder.visn_fc.visn_fc.weight");
    ensure!(
        bare != wrapped,
        "LXMERT needs exactly one original region namespace: encoder.visn_fc or lxmert.encoder.visn_fc"
    );
    Roles::in_namespace(
        source,
        if bare { "" } else { "lxmert." },
        FEATURE_WEIGHT,
        Some(DataType::Float32),
    )
}

fn bind_embeddings(
    roles: &mut Roles<'_>,
    width: usize,
    features: usize,
    boxes: usize,
) -> Result<RegionEmbeddings> {
    let mut pair = |projection, norm, input| -> Result<_> {
        Ok((
            linear(
                roles,
                &format!("encoder.visn_fc.{projection}"),
                width,
                input,
            )?,
            layer_norm(roles, &format!("encoder.visn_fc.{norm}"), width)?,
        ))
    };
    let (appearance, appearance_norm) = pair("visn_fc", "visn_layer_norm", features)?;
    let (boxes, box_norm) = pair("box_fc", "box_layer_norm", boxes)?;
    Ok(RegionEmbeddings {
        appearance,
        appearance_norm,
        boxes,
        box_norm,
    })
}

fn linear(roles: &mut Roles<'_>, name: &str, out: usize, input: usize) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{name}.weight"), &[out, input])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
        DataType::Float32,
    )?)
}

fn layer_norm(roles: &mut Roles<'_>, name: &str, width: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        roles.take_parameter(&format!("{name}.weight"), &[width])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
        1e-12,
        DataType::Float32,
    )?)
}
