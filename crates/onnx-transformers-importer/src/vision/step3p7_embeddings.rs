use super::step3p7_projector::validate_auto_map;
use crate::{
    CONFIG, EMBEDDING, HEAD, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    embedding::build_placeholder_embeddings, rms_lm_readout::build_rms_lm_readout,
};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    image_token_id: i64,
    text_config: Text,
    auto_map: Option<BTreeMap<String, String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    rms_norm_eps: Option<f32>,
}

pub struct ImportedStep3p7Embeddings {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_token_id: i64,
}

/// Import Step 3.7 Flash's original text embedding and image-placeholder assembly.
/// Pass projected rows in token order, with each image's local crops before its
/// global rows. With no placeholders, pass a zero-row `projected_features` tensor.
/// `inputs_embeds` is Float32; this component does not run the language decoder.
pub fn import_step3p7_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedStep3p7Embeddings> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 embedding assembly does not use context_limit; set it on the decoder instead"
    );
    let cfg = Config::read(directory)?;
    let (vocab, hidden) = cfg.text_config.geometry()?;
    ensure!(
        usize::try_from(cfg.image_token_id).is_ok_and(|id| id < vocab),
        "Step3.7 image_token_id {} must be inside vocabulary {vocab}; restore the original tokenizer geometry",
        cfg.image_token_id
    );
    let dtype = cfg.dtype()?;
    let source = open_text_shards(directory, &[EMBEDDING], admission.clone())?;
    let mut roles = Roles::new(&source, EMBEDDING, dtype)?;
    let table = roles.take_parameter(EMBEDDING, &[vocab, hidden])?;
    let graph = build_placeholder_embeddings(
        table,
        cfg.image_token_id,
        feature_dtype,
        options.graph_limits,
    )
    .context("build Step3.7 image-placeholder assembly with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component("step3p7_embeddings", graph, &source, admission)?;
    Ok(ImportedStep3p7Embeddings {
        graph: artifact.into_parts().0,
        weights,
        image_token_id: cfg.image_token_id,
    })
}

pub struct ImportedStep3p7Readout {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import final RMS normalization and the original vocabulary head.
/// Pass checkpoint-dtype `hidden_states` before the final norm; returns `logits`.
pub fn import_step3p7_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Readout> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 readout does not use context_limit; set it on the decoder instead"
    );
    let cfg = Config::read(directory)?;
    let (vocab, hidden) = cfg.text_config.geometry()?;
    let epsilon = cfg.text_config.rms_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Step3.7 rms_norm_eps={epsilon} must be finite and positive"
    );
    const NORM: &str = "model.norm.weight";
    let source = open_text_shards(directory, &[NORM, HEAD], admission.clone())?;
    let mut roles = Roles::new(&source, NORM, cfg.dtype()?)?;
    ensure!(
        !roles.source.contains_key("lm_head.bias"),
        "Step3.7 readout requires the original biasless vocabulary head"
    );
    let dtype = roles.dtype;
    let graph = build_rms_lm_readout(
        roles.take_parameter(NORM, &[hidden])?,
        1.,
        epsilon,
        roles.take_parameter(HEAD, &[vocab, hidden])?,
        dtype,
        options.graph_limits,
    )
    .context("build Step3.7 RMS normalization and vocabulary projection")?;
    let (component, weights) = bind_component(
        "step3p7_readout",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Readout {
        graph: component.into_parts().0,
        weights,
        dtype,
    })
}

impl Config {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        let cfg: Self = serde_json::from_slice(&bytes)
            .context("read the original Step3.7 parent image token and text geometry")?;
        ensure!(
            cfg.model_type == "step3p7"
                && cfg.text_config.model_type == "step3p5"
                && cfg.architectures.as_deref().is_none_or(|a| {
                    a == ["Step3p7ForConditionalGeneration"] || a == ["Step3p7Model"]
                }),
            "Step3.7 text components require the original multimodal Step3.7 config with nested Step3p5 text"
        );
        validate_auto_map(cfg.auto_map.as_ref())?;
        Ok(cfg)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        let text = &self.text_config;
        Ok(
            declared_dtype(text.dtype.as_deref(), text.torch_dtype.as_deref())?.or(declared_dtype(
                self.dtype.as_deref(),
                self.torch_dtype.as_deref(),
            )?),
        )
    }
}

impl Text {
    fn geometry(&self) -> Result<(usize, usize)> {
        let (vocab, hidden) = (self.vocab_size.get(), self.hidden_size.get());
        ensure!(
            i64::try_from(vocab).is_ok() && i64::try_from(hidden).is_ok(),
            "Step3.7 text geometry requires vocabulary {vocab} and hidden width {hidden} to fit Int64"
        );
        Ok((vocab, hidden))
    }
}

fn open_text_shards(
    directory: &Path,
    keys: &[&str],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Step3.7 SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Step3.7 SafeTensors index")?;
        index
            .open_selected(directory, keys.iter().copied(), admission)
            .context("open Step3.7 text weights; restore the original shards named in the index")
    } else {
        open_checkpoint_weights(directory, admission)
    }
}
