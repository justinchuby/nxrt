use super::geometry::{linear, norm};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::prompt_query_scoring::PromptQueryScoring,
    nn::{Activation, Mlp},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    detr_decoder_config: Option<Decoder>,
}

#[derive(Deserialize, Default)]
struct Decoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
}

pub struct ImportedSam3QueryScoring {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

/// Import detector query scoring from a SAM3 or SAM3 LiteText checkpoint.
/// Returns raw `pred_logits` for every decoder layer and query.
pub fn import_sam3_query_scoring_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3QueryScoring> {
    let bytes = vision_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind(&bytes, &source, "")?;
    let width = component.width.get();
    let graph = component
        .build(options.graph_limits)
        .context("build the SAM3 detector query scoring graph")?;
    let (artifact, weights) = bind_component(
        "sam3_query_scoring",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3QueryScoring {
        graph: artifact.into_parts().0,
        weights,
        width,
    })
}

pub(super) fn bind(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<PromptQueryScoring> {
    let (architecture, decoder_type) = match checkpoint_identity(bytes)?.model_type.as_str() {
        "sam3" => ("Sam3Model", "sam3_detr_decoder"),
        "sam3_lite_text" => ("Sam3LiteTextModel", "sam3_lite_text_detr_decoder"),
        name => anyhow::bail!(
            "SAM3 query scoring does not support model_type={name:?}; use a full Sam3Model or Sam3LiteTextModel checkpoint"
        ),
    };
    let config: Config = serde_json::from_slice(bytes).context("read SAM3 query scoring config")?;
    let decoder = config.detr_decoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == architecture))
            && decoder
                .model_type
                .as_deref()
                .is_none_or(|name| name == decoder_type)
            && decoder.auto_map.is_none(),
        "SAM3 query scoring requires a built-in {architecture} and its original {decoder_type} config"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "SAM3 query scoring requires original Float32 weights, got {dtype:?}"
    );
    let width = decoder
        .hidden_size
        .unwrap_or(NonZeroUsize::new(256).unwrap());
    let hidden = width.get();
    let inner = decoder.intermediate_size.map_or(2048, NonZeroUsize::get);
    ensure!(
        [hidden, inner].iter().all(|&n| i64::try_from(n).is_ok()),
        "SAM3 query scoring hidden_size={hidden} and intermediate_size={inner} must fit ONNX Int64"
    );
    let namespace = format!("{prefix}dot_product_scoring.");
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "query_proj.weight",
        Some(DataType::Float32),
    )?;
    let component = PromptQueryScoring {
        width,
        prompt_mlp: Mlp::new(
            linear(&mut roles, "text_mlp.layer1", inner, hidden)?,
            linear(&mut roles, "text_mlp.layer2", hidden, inner)?,
            Activation::Relu,
        )?,
        prompt_norm: norm(&mut roles, "text_mlp_out_norm", hidden)?,
        prompt_projection: linear(&mut roles, "text_proj", hidden, hidden)?,
        query_projection: linear(&mut roles, "query_proj", hidden, hidden)?,
    };
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SAM3 query scoring tensor {key:?}; restore the original scoring weights"
        );
    }
    Ok(component)
}
