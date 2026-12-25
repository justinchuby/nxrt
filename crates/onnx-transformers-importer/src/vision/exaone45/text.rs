use super::Config;
use crate::{
    ComponentArtifact, HEAD, INDEX, ImportOptions, ImportedCheckpoint, Roles, ShardIndex,
    TaskOptions, bind_component, build_dense, config, definition_with_roles,
    open_checkpoint_weights, read_checkpoint_metadata, registry,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{builder::Parameter, models::embedding::build_named_placeholder_embeddings};
use serde_json::Value;
use std::{path::Path, sync::Arc};

const TRUNK: &str = "model.language_model.";
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

pub struct ImportedExaone45Text {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub image_token_id: i64,
    pub video_token_id: i64,
}

/// Import EXAONE 4.5's main causal decoder and separate image/video token assembly.
/// Feed packed vision output as `image_features` or `video_features` in `feature_dtype`,
/// one row per matching placeholder. Use zero rows for absent modalities. The
/// decoder uses ordinary sequence positions and the shared explicit KV contract.
pub fn import_exaone45_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedExaone45Text> {
    let cfg = Config::read(directory)?;
    let mut text = cfg
        .text_config
        .context("EXAONE 4.5 requires the original text_config")?;
    let fields = text
        .as_object_mut()
        .context("EXAONE 4.5 text_config must be a config object")?;
    ensure!(
        matches!(
            fields.get("model_type").and_then(Value::as_str),
            Some("exaone4" | "exaone4_5_text")
        ),
        "EXAONE 4.5 language import requires the original nested EXAONE 4 config"
    );
    fields.insert("model_type".into(), Value::from("exaone4"));
    // These fields only describe the optional next-token proposal sidecar.
    for key in [
        "_num_mtp_layers",
        "num_nextn_predict_layers",
        "mtp_loss_scaling_factor",
        "mtp_share_layers",
    ] {
        fields.remove(key);
    }
    let text: config::Config = serde_json::from_value(text)
        .context("resolve the original EXAONE 4.5 language geometry")?;
    let image_token_id = cfg.image_token_id.unwrap_or(67);
    let video_token_id = cfg.video_token_id.unwrap_or(68);
    ensure!(
        image_token_id != video_token_id
            && [image_token_id, video_token_id]
                .into_iter()
                .all(|id| usize::try_from(id).is_ok_and(|id| id < text.vocab_size)),
        "EXAONE 4.5 image/video token IDs {image_token_id}/{video_token_id} must be distinct and inside vocabulary {}; restore the original tokenizer config",
        text.vocab_size
    );
    ensure!(
        cfg.vision_config.out_hidden_size.get() == text.hidden_size,
        "EXAONE 4.5 vision output width {} does not match text hidden_size {}; restore the matching parent config",
        cfg.vision_config.out_hidden_size,
        text.hidden_size
    );
    let profile = registry::built_in("exaone4")
        .context("built-in EXAONE 4 decoder profile is not registered")?;
    let geometry = text.geometry(profile)?;
    ensure!(
        cfg.tie_word_embeddings != Some(true) && !geometry.tied_head,
        "EXAONE 4.5 language import requires the released untied lm_head.weight; restore the original tie_word_embeddings config"
    );
    let dtype = text.declared_dtype()?.or(config::declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let is_language_role = |key: &str| key.starts_with(TRUNK) || key.starts_with("lm_head.");
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect EXAONE 4.5 language shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original EXAONE 4.5 language SafeTensors index")?;
        let keys: Vec<_> = index
            .weight_map
            .keys()
            .filter(|key| is_language_role(key))
            .cloned()
            .collect();
        ensure!(
            index.weight_map.contains_key(EMBEDDING) && index.weight_map.contains_key(HEAD),
            "EXAONE 4.5 language shard index must contain {EMBEDDING} and {HEAD}; restore the original index"
        );
        index
            .open_selected(
                directory,
                keys.iter().map(String::as_str),
                admission.clone(),
            )
            .context(
                "open EXAONE 4.5 language shards; restore the original files named in the index",
            )?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let mut roles = Roles::new(&source, EMBEDDING, dtype)?;
    roles.source.retain(|key, _| is_language_role(key));
    let definition = definition_with_roles(text, geometry, &source, roles, TRUNK)?;
    let table = definition
        .model
        .tensors
        .get(&definition.model.weights.embedding)
        .cloned()
        .context("EXAONE 4.5 token embedding lost its original checkpoint binding")?;
    let embeddings = build_named_placeholder_embeddings(
        Parameter::new(table),
        &[
            (
                "image_features",
                "image_rows",
                image_token_id,
                feature_dtype,
            ),
            (
                "video_features",
                "video_rows",
                video_token_id,
                feature_dtype,
            ),
        ],
        options.graph_limits,
    )
    .context("build EXAONE 4.5 image/video placeholder assembly")?;
    let (embeddings, embedding_weights) = bind_component(
        "exaone45_embeddings",
        embeddings,
        &source,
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
    )
    .context("build EXAONE 4.5 main causal decoder")?;
    let (artifact, weights) = bind_component(
        "exaone45_decoder",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = artifact.into_parts();
    Ok(ImportedExaone45Text {
        embeddings: embeddings.into_parts().0,
        embedding_weights,
        decoder: ImportedCheckpoint { model, weights },
        image_token_id,
        video_token_id,
    })
}
