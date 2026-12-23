use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{
        AbsoluteEncoder, AbsoluteNormalization, BERT_LAYERS, LayerLayout, LayerNormNames,
        LayerRoles, hidden_states_head, omit, qualified,
    },
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::{BERT_HEAD, MaskedLmGeometry, MaskedLmRoles},
};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::encoder::{
        ClassifierActivation, EncoderHead, EncoderPositions, EncoderPretrainingHead,
        SentenceObjective,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    input_embedding_size: Option<usize>,
    output_embedding_size: Option<usize>,
    embedding_size: Option<usize>,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "embedding_dropout_prob")]
    _embedding_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    tie_word_embeddings: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "finetuning_task")]
    _finetuning_task: Option<IgnoredAny>,
    #[serde(rename = "tokenizer_type")]
    _tokenizer_type: Option<IgnoredAny>,
}

const REMBERT_HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "cls.predictions.dense",
    norm: "cls.predictions.LayerNorm",
    decoder_weight: "cls.predictions.decoder.weight",
    decoder_biases: &["cls.predictions.decoder.bias"],
};
const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "pooler.dense",
    output: "classifier",
    activation: ClassifierActivation::Tanh,
};
const SENTENCE: ClassifierRoles = ClassifierRoles {
    transform: "pooler.dense",
    output: "cls.seq_relationship",
    activation: ClassifierActivation::Tanh,
};

struct Profile {
    name: &'static str,
    namespace: &'static str,
    class_prefix: &'static str,
    weight_prefix: &'static str,
    layers: &'static LayerRoles,
    normalization: AbsoluteNormalization,
    norm_names: LayerNormNames,
    input_projection: Option<&'static str>,
    mask_head: &'static MaskedLmRoles,
    vocabulary: Vocabulary,
    sentence_head: bool,
}

enum Vocabulary {
    TiedByDefault,
    Independent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BertHead {
    Standard(CheckpointHead),
    Pretraining,
    NextSentence,
}

impl BertHead {
    pub(super) fn resolve(
        architecture: Option<&[String]>,
        class_prefix: &str,
        name: &str,
        task: EncoderTask,
        sentence_head: bool,
    ) -> Result<Self> {
        match (sentence_head, architecture) {
            (true, Some([class])) if class.strip_prefix(class_prefix) == Some("ForPreTraining") => {
                ensure!(
                    matches!(
                        task,
                        EncoderTask::Features
                            | EncoderTask::MaskedLanguage
                            | EncoderTask::BertPretraining
                            | EncoderTask::NextSentencePrediction
                    ),
                    "{name} pretraining does not contain the requested task head; select features, masked language, pretraining or next-sentence logits"
                );
                Ok(Self::Pretraining)
            }
            (true, Some([class]))
                if class.strip_prefix(class_prefix) == Some("ForNextSentencePrediction") =>
            {
                ensure!(
                    matches!(
                        task,
                        EncoderTask::Features | EncoderTask::NextSentencePrediction
                    ),
                    "{name} next-sentence prediction does not contain the requested head; select features or next-sentence logits"
                );
                Ok(Self::NextSentence)
            }
            _ => {
                let head = checkpoint_head(architecture, class_prefix)?;
                task.validate_checkpoint(head, name)?;
                Ok(Self::Standard(head))
            }
        }
    }

    pub(super) fn labels(
        self,
        declared: Option<usize>,
        id2label: Option<&BTreeMap<usize, String>>,
        label2id: Option<&BTreeMap<String, usize>>,
    ) -> Result<Option<usize>> {
        match self {
            Self::Standard(head) => task_labels(head, declared, id2label, label2id),
            Self::Pretraining | Self::NextSentence => Ok(None),
        }
    }

    fn has_mlm(self) -> bool {
        matches!(
            self,
            Self::Pretraining | Self::Standard(CheckpointHead::MaskedLanguage)
        )
    }
}

pub(super) struct BertTask {
    pub head: BertHead,
    pub task: EncoderTask,
    pub labels: Option<usize>,
    pub sentence_head: bool,
    pub mask_head: &'static MaskedLmRoles,
    pub geometry: MaskedLmGeometry,
    pub tied: bool,
    pub activation: Activation,
}

impl BertTask {
    pub(super) fn bind(
        &self,
        roles: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        prefix: &str,
        embedding: &str,
    ) -> Result<EncoderHead> {
        let hidden = self.geometry.hidden;
        let pooler = qualified(prefix, CLASSIFIER.transform);
        let has_mlm = self.head.has_mlm();
        if self.task == EncoderTask::BertPretraining {
            return Ok(EncoderHead::Pretraining(Box::new(EncoderPretrainingHead {
                masked: self.mask_head.bind_head(
                    roles,
                    source,
                    self.geometry,
                    embedding,
                    self.tied,
                    self.activation,
                )?,
                sentence: SENTENCE.bind_head(roles, &pooler, hidden, 2)?,
                objective: SentenceObjective::NextSentence,
            })));
        }
        if self.task == EncoderTask::NextSentencePrediction {
            if has_mlm {
                self.mask_head.omit(roles, self.geometry)?;
            }
            return SENTENCE.bind(roles, &pooler, hidden, 2);
        }
        if self.sentence_head && (has_mlm || self.head == BertHead::NextSentence) {
            SENTENCE.omit(roles, &pooler, hidden, 2)?;
        }
        if self.task == EncoderTask::MaskedLanguage {
            return self.mask_head.bind(
                roles,
                source,
                self.geometry,
                embedding,
                self.tied,
                self.activation,
            );
        }
        if matches!(
            self.head,
            BertHead::Standard(
                CheckpointHead::Base
                    | CheckpointHead::QuestionAnswering
                    | CheckpointHead::TokenClassification
            )
        ) {
            omit(roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
            omit(roles, &format!("{pooler}.bias"), &[hidden])?;
        }
        if self.head == BertHead::Standard(CheckpointHead::QuestionAnswering) {
            return span_prediction(roles, hidden, self.task);
        }
        if let Some(labels) = self.labels {
            if self.head == BertHead::Standard(CheckpointHead::TokenClassification) {
                return token_classifier(roles, hidden, labels, self.task);
            }
            if self.task == EncoderTask::SequenceClassification {
                return CLASSIFIER.bind(roles, &pooler, hidden, labels);
            }
            CLASSIFIER.omit(roles, &pooler, hidden, labels)?;
        } else if has_mlm {
            self.mask_head.omit(roles, self.geometry)?;
        }
        Ok(hidden_states_head(hidden))
    }
}

const BERT: Profile = Profile {
    name: "BERT",
    namespace: "bert",
    class_prefix: "Bert",
    weight_prefix: "bert",
    layers: &BERT_LAYERS,
    normalization: AbsoluteNormalization::PostResidual,
    norm_names: LayerNormNames::BertLegacy,
    input_projection: None,
    mask_head: &BERT_HEAD,
    vocabulary: Vocabulary::TiedByDefault,
    sentence_head: true,
};

const REMBERT: Profile = Profile {
    name: "RemBERT",
    namespace: "rembert",
    class_prefix: "RemBert",
    weight_prefix: "rembert",
    layers: &BERT_LAYERS,
    normalization: AbsoluteNormalization::PostResidual,
    norm_names: LayerNormNames::Canonical,
    input_projection: Some("encoder.embedding_hidden_mapping_in"),
    mask_head: &REMBERT_HEAD,
    vocabulary: Vocabulary::Independent,
    sentence_head: false,
};

const MEGATRON_LAYERS: LayerRoles = LayerRoles {
    attention_norm: "attention.ln",
    ffn_norm: "ln",
    ..BERT_LAYERS
};

const MEGATRON: Profile = Profile {
    name: "MegatronBERT",
    namespace: "megatron-bert",
    class_prefix: "MegatronBert",
    weight_prefix: "bert",
    layers: &MEGATRON_LAYERS,
    normalization: AbsoluteNormalization::PreResidual {
        embedding: None,
        final_norm: "encoder.ln",
    },
    norm_names: LayerNormNames::Canonical,
    input_projection: None,
    mask_head: &BERT_HEAD,
    vocabulary: Vocabulary::TiedByDefault,
    sentence_head: true,
};

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(bytes, task, BERT)
}

pub(crate) fn prepare_rembert(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(bytes, task, REMBERT)
}

pub(crate) fn prepare_megatron(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(bytes, task, MEGATRON)
}

fn prepare_profile(bytes: &[u8], task: EncoderTask, profile: Profile) -> Result<PreparedEncoder> {
    let name = profile.name;
    let config: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {name} config.json; supply the original data-only absolute-position config")
    })?;
    let head = BertHead::resolve(
        config.architectures.as_deref(),
        profile.class_prefix,
        name,
        task,
        profile.sentence_head,
    )?;
    let labels = head.labels(
        config.num_labels,
        config.id2label.as_ref(),
        config.label2id.as_ref(),
    )?;
    ensure!(
        !config.is_decoder.unwrap_or(false) && !config.add_cross_attention.unwrap_or(false),
        "{name} feature extraction requires bidirectional self-attention without decoder or cross-attention settings"
    );
    ensure!(
        config
            .position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "position_embedding_type {:?} is unsupported for {name} feature extraction; use absolute positions",
        config.position_embedding_type
    );
    let activation = match config.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "hidden_act={value:?} is unsupported for {name}; supply the original GELU activation"
        ),
    };
    ensure!(
        config.layer_norm_eps.is_finite() && config.layer_norm_eps > 0.,
        "layer_norm_eps={} must be finite and positive; restore the original {name} normalization epsilon",
        config.layer_norm_eps
    );
    let (embedding_projection, output_width) = if let Some(role) = profile.input_projection {
        let input = config.input_embedding_size.context(
            "RemBERT requires input_embedding_size; restore the original input table width",
        )?;
        let output = config.output_embedding_size.context("RemBERT requires output_embedding_size; restore the original vocabulary projection width")?;
        ensure!(
            config.embedding_size.is_none_or(|legacy| legacy == input),
            "RemBERT legacy embedding_size={:?} disagrees with input_embedding_size={input}; restore the original embedding geometry",
            config.embedding_size
        );
        (Some((input, role)), output)
    } else {
        ensure!(
            config.input_embedding_size.is_none()
                && config.output_embedding_size.is_none()
                && config.embedding_size.is_none(),
            "{name} expects embeddings at hidden_size; restore the original config without separate embedding widths"
        );
        (None, config.hidden_size)
    };
    let input_width = embedding_projection.map_or(config.hidden_size, |(n, _)| n);
    let tied = match profile.vocabulary {
        Vocabulary::TiedByDefault => config.tie_word_embeddings.unwrap_or(true),
        Vocabulary::Independent => {
            ensure!(
                !head.has_mlm() || !config.tie_word_embeddings.unwrap_or(false),
                "{name} uses an independent vocabulary matrix; restore the original decoder weights and tie_word_embeddings=false"
            );
            false
        }
    };
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("vocab_size", config.vocab_size),
        ("max_position_embeddings", config.max_position_embeddings),
        ("type_vocab_size", config.type_vocab_size),
        ("input embedding width", input_width),
        ("output embedding width", output_width),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "{name} {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "{name} num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "{name} hidden_size={} must divide evenly across num_attention_heads={}; restore the original head geometry",
        config.hidden_size,
        config.num_attention_heads
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let hidden = config.hidden_size;
    let encoder = AbsoluteEncoder {
        namespace: profile.namespace,
        weight_prefix: profile.weight_prefix,
        hidden,
        embedding_projection,
        intermediate: config.intermediate_size,
        layers: config.num_hidden_layers,
        shared_groups: None,
        vocab: config.vocab_size,
        positions: config.max_position_embeddings,
        context: config.max_position_embeddings,
        token_types: Some(config.type_vocab_size),
        position_encoding: Default::default(),
        normalization: profile.normalization,
        norm_names: profile.norm_names,
        epsilon: config.layer_norm_eps,
        activation,
    };
    let geometry = MaskedLmGeometry {
        width: output_width,
        ..(&encoder).into()
    };
    let task_head = BertTask {
        head,
        task,
        labels,
        sentence_head: profile.sentence_head,
        mask_head: profile.mask_head,
        geometry,
        tied,
        activation,
    };
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: profile.layers,
                heads: config.num_attention_heads,
            },
            |roles, prefix, embedding| task_head.bind(roles, source, prefix, embedding),
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
