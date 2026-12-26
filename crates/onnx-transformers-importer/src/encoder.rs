mod absolute;
pub(crate) mod albert;
pub(crate) mod bert;
pub(crate) mod bert_generation;
mod classification;
pub(crate) mod clip_text;
pub(crate) mod contrastive_stack;
pub(crate) mod convbert;
pub(crate) mod deberta;
pub(crate) mod distilbert;
pub(crate) mod dpr;
pub(crate) mod electra;
pub(crate) mod embedding_gemma2;
pub(crate) mod fnet;
pub(crate) mod layoutlm;
pub(crate) mod longformer;
mod masked_lm;
pub(crate) mod modernbert;
pub(crate) mod mpnet;
pub(crate) mod postnorm_rotary;
pub(crate) mod roberta;
pub(crate) mod roformer;
pub(crate) mod sam3_lite_text;
pub(crate) mod siglip_text;
pub(crate) mod squeezebert;
pub(crate) mod xlm;

use crate::{
    CONFIG, ImportOptions, open_checkpoint_weights, read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::encoder::{
    BuiltEncoderModel, EncoderDefinition, EncoderPositions, EncoderRequestPorts, MediaPlaceholder,
    NonCausalEncoder,
};
use std::{path::Path, sync::Arc};

pub(crate) type PreparedEncoder =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<(EncoderDefinition, EncoderPositions)>>;

pub struct ImportedEncoderCheckpoint {
    pub model: BuiltEncoderModel,
    pub weights: Arc<WeightStore>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncoderTask {
    Features,
    MaskedLanguage,
    SequenceClassification,
    TokenClassification,
    QuestionAnswering,
    ReplacedTokenDetection,
    BertPretraining,
    NextSentencePrediction,
    AlbertPretraining,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckpointHead {
    Base,
    MaskedLanguage,
    SequenceClassification,
    TokenClassification,
    QuestionAnswering,
}

fn checkpoint_head(architectures: Option<&[String]>, stem: &str) -> Result<CheckpointHead> {
    let class = match architectures {
        None => return Ok(CheckpointHead::Base),
        Some([class]) => class.strip_prefix(stem),
        _ => None,
    };
    match class {
        Some("Model") => Ok(CheckpointHead::Base),
        Some("ForMaskedLM") => Ok(CheckpointHead::MaskedLanguage),
        Some("ForSequenceClassification") => Ok(CheckpointHead::SequenceClassification),
        Some("ForTokenClassification") => Ok(CheckpointHead::TokenClassification),
        Some("ForQuestionAnswering") => Ok(CheckpointHead::QuestionAnswering),
        _ => anyhow::bail!(
            "architectures {architectures:?} are unsupported; use {stem}Model, {stem}ForMaskedLM, {stem}ForSequenceClassification, {stem}ForTokenClassification, or a supported {stem}ForQuestionAnswering"
        ),
    }
}

impl EncoderTask {
    fn validate_checkpoint(self, head: CheckpointHead, architecture: &str) -> Result<()> {
        match self {
            Self::MaskedLanguage => ensure!(
                head == CheckpointHead::MaskedLanguage,
                "{architecture} is not declared as a masked-language checkpoint; use the ForMaskedLM architecture or request feature extraction instead"
            ),
            Self::SequenceClassification => ensure!(
                head == CheckpointHead::SequenceClassification,
                "{architecture} is not declared as a sequence-classification checkpoint; use the ForSequenceClassification architecture"
            ),
            Self::TokenClassification => ensure!(
                head == CheckpointHead::TokenClassification,
                "{architecture} is not declared as a token-classification checkpoint; use the ForTokenClassification architecture"
            ),
            Self::QuestionAnswering => ensure!(
                head == CheckpointHead::QuestionAnswering,
                "{architecture} is not declared as an extractive question-answering checkpoint; use the ForQuestionAnswering architecture"
            ),
            Self::ReplacedTokenDetection => anyhow::bail!(
                "{architecture} is not declared as a replaced-token detection checkpoint; use an ELECTRA ForPreTraining checkpoint"
            ),
            Self::BertPretraining | Self::NextSentencePrediction => anyhow::bail!(
                "{architecture} is not declared as a BERT-style sentence-relationship checkpoint; use a supported ForPreTraining or ForNextSentencePrediction class"
            ),
            Self::AlbertPretraining => anyhow::bail!(
                "{architecture} is not declared as a sentence-order pretraining checkpoint; use AlbertForPreTraining"
            ),
            Self::Features => {}
        }
        Ok(())
    }
}

/// Build a batch-one feature encoder. DPR returns a first-token embedding;
/// other profiles return token rows without a task head.
/// The request supplies `input_ids`, `attention_mask`, and `token_type_ids` when used by the
/// model. Position IDs follow the source profile. The graph and store retain original SafeTensors mappings.
pub fn import_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(directory, admission, options, EncoderTask::Features)
}

/// Build a batch-one masked-language model that emits logits for every input token.
/// The request uses the checkpoint's normal encoder ports; insert mask tokens in `input_ids`.
pub fn import_masked_lm_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(directory, admission, options, EncoderTask::MaskedLanguage)
}

/// Build a batch-one sequence classifier with raw logits in checkpoint label order.
pub fn import_sequence_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::SequenceClassification,
    )
}

/// Build a batch-one token classifier with raw logits for each token in checkpoint label order.
pub fn import_token_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::TokenClassification,
    )
}

/// Build a batch-one replaced-token detector emitting one raw score per token
/// as `[1, sequence]`. For probabilities, apply a sigmoid to those scores.
pub fn import_replaced_token_detection_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::ReplacedTokenDetection,
    )
}

/// Build an extractive question-answering encoder with Float32 `[1, sequence]`
/// `start_logits` and `end_logits`. Tokenization and span selection are caller-owned.
pub fn import_question_answering_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::QuestionAnswering,
    )
}

/// Build BERT-style pretraining inference with `prediction_logits` and
/// `seq_relationship_logits`; training losses are not part of the graph.
pub fn import_bert_pretraining_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(directory, admission, options, EncoderTask::BertPretraining)
}

/// Build the BERT-style next-sentence classifier with `[1, 2]` raw `logits`.
pub fn import_next_sentence_prediction_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::NextSentencePrediction,
    )
}

/// Build ALBERT pretraining inference with `prediction_logits` and `sop_logits`.
/// Training losses are not part of the graph.
pub fn import_albert_pretraining_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderCheckpoint> {
    import_encoder_task(
        directory,
        admission,
        options,
        EncoderTask::AlbertPretraining,
    )
}

fn import_encoder_task(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    task: EncoderTask,
) -> Result<ImportedEncoderCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let profile = registry::encoder(&identity.model_type).with_context(|| {
        format!(
            "model_type {:?} is not a supported feature encoder; supply a documented encoder checkpoint",
            identity.model_type
        )
    })?;
    let resolve = (profile.prepare)(&bytes, task)
        .with_context(|| format!("resolve encoder config in {}", directory.display()))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "encoder checkpoint exceeds the 16384-tensor limit; select a supported encoder"
    );
    let (definition, positions) = resolve(&source)?;
    build_encoder_component(
        definition,
        positions,
        &source,
        admission,
        options,
        profile,
        &[],
    )
}

fn build_encoder_component(
    definition: EncoderDefinition,
    positions: EncoderPositions,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    profile: &crate::family_registry::EncoderProfile,
    media: &[MediaPlaceholder<'_>],
) -> Result<ImportedEncoderCheckpoint> {
    let token_type_ids = definition.token_types.is_some();
    let module = NonCausalEncoder::new(definition, options.graph_limits.max_inline_bytes)
        .context("construct the Mobius encoder; verify source weights and graph limits")?
        .with_embedding_sum_order(profile.embedding_sum_order);
    let mut model = module
        .build_with_media_ports(
            EncoderRequestPorts {
                attention_mask: profile.attention_mask,
                token_type_ids,
                positions,
            },
            media,
            options.context_limit,
            options.graph_limits,
        )
        .context("build the encoder task; verify original tensor roles and geometry")?;
    let (graph, weights) = crate::bind_component(
        "encoder",
        crate::ComponentArtifact::from_graph(model.graph),
        source,
        admission,
    )?;
    model.graph = graph.into_parts().0;
    Ok(ImportedEncoderCheckpoint { model, weights })
}
