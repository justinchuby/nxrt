use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::absolute_seq2seq::{
        AbsolutePositions, AbsoluteSequence, AffineNorm, AttentionScale, AttentionWeights,
        CrossDecoderLayer, DecoderStack, EmbeddingNormSite, EncoderMemory, EncoderStack,
        LogitsBias, Seq2SeqLayer, StackNormalization, TokenInput,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod bart_derivatives;
pub(crate) use bart_derivatives::{MVP, PLBART};

const SHARED: &str = "model.shared.weight";
const ENCODER_EMBEDDING: &str = "model.encoder.embed_tokens.weight";
const DECODER_EMBEDDING: &str = "model.decoder.embed_tokens.weight";
const OUTPUT: &str = "lm_head.weight";
const LOGITS_BIAS: &str = "final_logits_bias";
const NORM_EPSILON: f32 = 1e-5;

pub struct ImportedAbsoluteSeq2SeqCheckpoint {
    pub encoder: Graph,
    pub decoder: ComponentArtifact,
    pub encoder_weights: Arc<WeightStore>,
    pub decoder_weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    /// Number of source token IDs.
    pub vocab_size: usize,
    /// Number of target token IDs and output logits.
    pub decoder_vocab_size: usize,
    pub decoder_start_token_id: Option<u32>,
}

const fn registration(model_type: &'static str) -> FamilyRegistration {
    FamilyRegistration::new(model_type)
        .with_explicit_component("import_absolute_seq2seq_checkpoint")
}

pub(crate) const BART: FamilyRegistration = registration("bart");
pub(crate) const MBART: FamilyRegistration = registration("mbart");
pub(crate) const BLENDERBOT: FamilyRegistration = registration("blenderbot");
pub(crate) const BLENDERBOT_SMALL: FamilyRegistration = registration("blenderbot-small");
pub(crate) const M2M100: FamilyRegistration = registration("m2m_100");
pub(crate) const MARIAN: FamilyRegistration = registration("marian");
pub(crate) const PEGASUS: FamilyRegistration = registration("pegasus");

/// Import a supported absolute-position encoder and decoder with typed
/// self-attention feedback, lowered to standard ONNX.
///
/// The encoder consumes `input_ids` and `attention_mask`; pass its
/// `encoder_hidden_states` and the same mask as `encoder_attention_mask` to the
/// decoder, together with the new `decoder_input_ids`, a `decoder_attention_mask`
/// spanning the cached and new tokens, and each declared past K/V tensor. Start
/// with zero-length past tensors and feed back the matching present tensors.
/// Supply all-one masks for unpadded sequences and keep each prefix within the
/// advertised context. The decoder returns logits for the new tokens only.
pub fn import_absolute_seq2seq_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedAbsoluteSeq2SeqCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let resolve = prepare(&bytes, options.context_limit)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prepared = resolve(&source)?;
    let encoder = prepared
        .sequence
        .build_encoder(&prepared.encoder, options.graph_limits)
        .context(
            "build the absolute-position encoder; check source role shapes and graph limits",
        )?;
    let decoder = prepared
        .sequence
        .build_decoder(
            &prepared.decoder,
            NonZeroUsize::new(prepared.max_sequence_length).context(
                "cached decoder needs a positive context; restore its position configuration",
            )?,
            options.graph_limits,
        )
        .context(
            "build the cached absolute-position decoder; check source role shapes and graph limits",
        )?;
    let (encoder, encoder_weights) = bind_component(
        "encoder",
        ComponentArtifact::from_graph(encoder),
        &source,
        admission.clone(),
    )?;
    let (decoder, decoder_weights) = bind_component("decoder", decoder, &source, admission)?;
    Ok(ImportedAbsoluteSeq2SeqCheckpoint {
        encoder: encoder.into_parts().0,
        decoder,
        encoder_weights,
        decoder_weights,
        max_sequence_length: prepared.max_sequence_length,
        vocab_size: prepared.vocab_size,
        decoder_vocab_size: prepared.decoder_vocab_size,
        decoder_start_token_id: prepared.decoder_start_token_id,
    })
}

struct PreparedComponents {
    sequence: AbsoluteSequence,
    encoder: EncoderStack,
    decoder: DecoderStack,
    max_sequence_length: usize,
    vocab_size: usize,
    decoder_vocab_size: usize,
    decoder_start_token_id: Option<u32>,
}

type Prepared = Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<PreparedComponents>>;

fn enabled() -> bool {
    true
}

fn default_padding_token() -> Option<u32> {
    Some(1)
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(untagged)]
enum DecoderStart {
    Explicit(Option<u32>),
    #[default]
    #[serde(skip)]
    FamilyDefault,
}

#[derive(Clone, Copy)]
struct Profile {
    architecture: &'static str,
    positions: PositionSource,
    embedding_norms: [Option<EmbeddingNormSite>; 2],
    pre_norm: bool,
    scale_embedding: bool,
    activation: &'static str,
    logits_bias: bool,
    configurable_vocab: bool,
    decoder_start: Option<u32>,
    legacy_layernorm_variant: Option<&'static str>,
}

#[derive(Clone, Copy)]
enum PositionSource {
    Table {
        offset: usize,
        frozen: bool,
        may_regenerate: bool,
    },
    CountedSinusoidal,
}

#[derive(Clone, Copy)]
enum PositionLayout {
    Table {
        offset: usize,
        rows: usize,
        may_regenerate: bool,
    },
    CountedSinusoidal {
        pad_id: u32,
    },
}

impl Profile {
    fn for_type(model_type: &str) -> Result<Self> {
        use EmbeddingNormSite::{AfterPosition, BeforePosition};
        const BART_PROFILE: Profile = Profile {
            architecture: "BartForConditionalGeneration",
            positions: PositionSource::Table {
                offset: 2,
                frozen: false,
                may_regenerate: false,
            },
            embedding_norms: [Some(AfterPosition); 2],
            pre_norm: false,
            scale_embedding: false,
            activation: "gelu",
            logits_bias: true,
            configurable_vocab: false,
            decoder_start: Some(2),
            legacy_layernorm_variant: None,
        };
        if let Some(profile) = bart_derivatives::profile(model_type, BART_PROFILE) {
            return Ok(profile);
        }
        const BLENDERBOT_PROFILE: Profile = Profile {
            architecture: "BlenderbotForConditionalGeneration",
            positions: PositionSource::Table {
                offset: 0,
                frozen: false,
                may_regenerate: false,
            },
            embedding_norms: [None; 2],
            pre_norm: true,
            decoder_start: Some(1),
            legacy_layernorm_variant: Some("prelayernorm"),
            ..BART_PROFILE
        };
        match model_type {
            "bart" => Ok(BART_PROFILE),
            "mbart" => Ok(Self {
                architecture: "MBartForConditionalGeneration",
                pre_norm: true,
                decoder_start: None,
                ..BART_PROFILE
            }),
            "blenderbot" => Ok(BLENDERBOT_PROFILE),
            "blenderbot-small" => Ok(Self {
                architecture: "BlenderbotSmallForConditionalGeneration",
                embedding_norms: [Some(AfterPosition), Some(BeforePosition)],
                pre_norm: false,
                legacy_layernorm_variant: Some("xlm"),
                ..BLENDERBOT_PROFILE
            }),
            "pegasus" => Ok(Self {
                architecture: "PegasusForConditionalGeneration",
                positions: PositionSource::Table {
                    offset: 0,
                    frozen: true,
                    may_regenerate: false,
                },
                decoder_start: Some(0),
                legacy_layernorm_variant: None,
                ..BLENDERBOT_PROFILE
            }),
            "marian" => Ok(Self {
                architecture: "MarianMTModel",
                positions: PositionSource::Table {
                    offset: 0,
                    frozen: true,
                    may_regenerate: true,
                },
                embedding_norms: [None; 2],
                configurable_vocab: true,
                decoder_start: Some(58_100),
                ..BART_PROFILE
            }),
            "m2m_100" => Ok(Self {
                architecture: "M2M100ForConditionalGeneration",
                positions: PositionSource::CountedSinusoidal,
                scale_embedding: true,
                activation: "relu",
                logits_bias: false,
                decoder_start: Some(2),
                legacy_layernorm_variant: None,
                ..BLENDERBOT_PROFILE
            }),
            _ => anyhow::bail!(
                "model_type={model_type:?} is unsupported; supply an original BART, mBART, PLBART, prompt-free MVP, BlenderBot, BlenderBot Small, Marian, Pegasus, or M2M100 conditional generation checkpoint"
            ),
        }
    }

    fn resolve_decoder_start(self, token: DecoderStart) -> Option<u32> {
        match token {
            DecoderStart::Explicit(id) => id,
            DecoderStart::FamilyDefault => self.decoder_start,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    d_model: usize,
    vocab_size: usize,
    decoder_vocab_size: Option<usize>,
    #[serde(default = "enabled")]
    share_encoder_decoder_embeddings: bool,
    max_position_embeddings: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    decoder_ffn_dim: usize,
    activation_function: Option<String>,
    scale_embedding: Option<bool>,
    #[serde(default = "enabled")]
    tie_word_embeddings: bool,
    #[serde(default = "enabled")]
    is_encoder_decoder: bool,
    #[serde(default)]
    is_decoder: bool,
    #[serde(default)]
    decoder_start_token_id: DecoderStart,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_attn_implementation")]
    attention_implementation: Option<String>,
    // Historical config flags are admitted only when consistent with the pinned topology.
    num_hidden_layers: Option<usize>,
    normalize_before: Option<bool>,
    normalize_embedding: Option<bool>,
    add_final_layer_norm: Option<bool>,
    add_bias_logits: Option<bool>,
    static_position_embeddings: Option<bool>,
    extra_pos_embeddings: Option<usize>,
    layernorm_variant: Option<String>,
    extra_layer_norm: Option<bool>,
    use_prompt: Option<bool>,
    prompt_length: Option<usize>,
    prompt_mid_dim: Option<usize>,
    // Validate training probabilities even though eval mode does not sample them.
    #[serde(default)]
    attention_dropout: f32,
    #[serde(default)]
    activation_dropout: f32,
    #[serde(default)]
    dropout: f32,
    #[serde(default)]
    encoder_layerdrop: f32,
    #[serde(default)]
    decoder_layerdrop: f32,
    // Classifier, generation-policy, and serialization metadata do not affect these ports.
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "classif_dropout")]
    _classif_dropout: Option<IgnoredAny>,
    #[serde(rename = "init_std")]
    _init_std: Option<IgnoredAny>,
    #[serde(default = "default_padding_token")]
    pad_token_id: Option<u32>,
    #[serde(rename = "unk_token_id")]
    _unk_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "forced_bos_token_id")]
    _forced_bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "forced_eos_token_id")]
    _forced_eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "force_bos_token_to_be_generated")]
    _force_bos_token_to_be_generated: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "output_past")]
    _output_past: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "id2label")]
    _id2label: Option<IgnoredAny>,
    #[serde(rename = "label2id")]
    _label2id: Option<IgnoredAny>,
    #[serde(rename = "num_labels")]
    _num_labels: Option<IgnoredAny>,
    #[serde(rename = "_num_labels")]
    _legacy_num_labels: Option<IgnoredAny>,
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
    #[serde(rename = "max_length")]
    _max_length: Option<IgnoredAny>,
    #[serde(rename = "min_length")]
    _min_length: Option<IgnoredAny>,
    #[serde(rename = "length_penalty")]
    _length_penalty: Option<IgnoredAny>,
    #[serde(rename = "early_stopping")]
    _early_stopping: Option<IgnoredAny>,
    #[serde(rename = "num_beams")]
    _num_beams: Option<IgnoredAny>,
    #[serde(rename = "bad_words_ids")]
    _bad_words_ids: Option<IgnoredAny>,
    #[serde(rename = "no_repeat_ngram_size")]
    _no_repeat_ngram_size: Option<IgnoredAny>,
    #[serde(rename = "encoder_no_repeat_ngram_size")]
    _encoder_no_repeat_ngram_size: Option<IgnoredAny>,
    // Not read by the pinned BlenderBot, BlenderBot Small, or Pegasus modeling code.
    #[serde(rename = "do_blenderbot_90_layernorm")]
    _do_blenderbot_90_layernorm: Option<bool>,
    #[serde(rename = "task_specific_params")]
    _task_specific_params: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

fn prepare(bytes: &[u8], context_limit: Option<NonZeroUsize>) -> Result<Prepared> {
    let config: Config = serde_json::from_slice(bytes).context(
        "read absolute-position seq2seq config.json; supply the original data-only config",
    )?;
    let profile = Profile::for_type(&config.model_type)?;
    let architecture = profile.architecture;
    ensure!(
        config.model_type == "mvp"
            || (config.use_prompt.is_none()
                && config.prompt_length.is_none()
                && config.prompt_mid_dim.is_none()),
        "MVP prompt settings are not part of {architecture}; restore the original model config"
    );
    ensure!(
        config.use_prompt != Some(true),
        "{architecture} use_prompt=true requires learned attention-prefix graphs; supply a prompt-free checkpoint"
    );
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|classes| classes.as_slice() == [architecture])
            && config.is_encoder_decoder
            && !config.is_decoder,
        "absolute-position seq2seq requires {architecture} and encoder-decoder mode; got model_type={:?}, architectures={:?}, is_encoder_decoder={}, is_decoder={}",
        config.model_type,
        config.architectures,
        config.is_encoder_decoder,
        config.is_decoder
    );
    let decoder_vocab_size = validate_vocab(&config, profile)?;
    ensure!(
        config
            .attention_implementation
            .as_deref()
            .is_none_or(|implementation| implementation == "eager"),
        "{architecture} _attn_implementation={:?} is unsupported; these graphs implement the pinned eager additive-mask semantics",
        config.attention_implementation
    );
    for (field, probability) in [
        ("attention_dropout", config.attention_dropout),
        ("activation_dropout", config.activation_dropout),
        ("dropout", config.dropout),
        ("encoder_layerdrop", config.encoder_layerdrop),
        ("decoder_layerdrop", config.decoder_layerdrop),
    ] {
        ensure!(
            (0.0..=1.0).contains(&probability),
            "{architecture} {field}={probability} must be a probability in [0, 1]; restore the original config"
        );
    }
    for (field, actual, supported) in [
        (
            "normalize_before",
            config.normalize_before,
            profile.pre_norm,
        ),
        (
            "normalize_embedding",
            config.normalize_embedding,
            profile.embedding_norms[0].is_some(),
        ),
        (
            "add_final_layer_norm",
            config.add_final_layer_norm,
            profile.pre_norm,
        ),
        ("add_bias_logits", config.add_bias_logits, false),
        (
            "static_position_embeddings",
            config.static_position_embeddings,
            matches!(
                profile.positions,
                PositionSource::Table { frozen: true, .. }
            ),
        ),
        ("extra_layer_norm", config.extra_layer_norm, false),
    ] {
        ensure!(
            actual.is_none_or(|value| value == supported),
            "{architecture} {field}={actual:?} conflicts with the pinned topology (requires {supported})"
        );
    }
    ensure!(
        config
            .layernorm_variant
            .as_deref()
            .is_none_or(|name| Some(name) == profile.legacy_layernorm_variant),
        "{architecture} layernorm_variant={:?} conflicts with the supported layout {:?}; use the original config",
        config.layernorm_variant,
        profile.legacy_layernorm_variant
    );
    let position_offset = match profile.positions {
        PositionSource::Table { offset, .. } => offset,
        PositionSource::CountedSinusoidal => 0,
    };
    ensure!(
        config
            .extra_pos_embeddings
            .is_none_or(|n| n == position_offset),
        "{architecture} extra_pos_embeddings={:?} conflicts with the pinned offset {position_offset}",
        config.extra_pos_embeddings
    );
    ensure!(
        config
            .num_hidden_layers
            .is_none_or(|n| n == config.encoder_layers),
        "{architecture} num_hidden_layers={:?} conflicts with encoder_layers={}; restore the original layer counts",
        config.num_hidden_layers,
        config.encoder_layers
    );
    for (field, value) in [
        ("d_model", config.d_model),
        ("vocab_size", config.vocab_size),
        ("max_position_embeddings", config.max_position_embeddings),
        ("encoder_layers", config.encoder_layers),
        ("decoder_layers", config.decoder_layers),
        ("encoder_attention_heads", config.encoder_attention_heads),
        ("decoder_attention_heads", config.decoder_attention_heads),
        ("encoder_ffn_dim", config.encoder_ffn_dim),
        ("decoder_ffn_dim", config.decoder_ffn_dim),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "{architecture} {field}={value} must be positive and fit ONNX Int64"
        );
    }
    for (field, heads) in [
        ("encoder_attention_heads", config.encoder_attention_heads),
        ("decoder_attention_heads", config.decoder_attention_heads),
    ] {
        ensure!(
            config.d_model.is_multiple_of(heads),
            "{architecture} {field}={heads} must divide d_model={}",
            config.d_model
        );
    }
    ensure!(
        config.encoder_layers <= 512 && config.decoder_layers <= 512,
        "{architecture} layer counts must each be at most 512; select a smaller checkpoint"
    );
    let positions = match profile.positions {
        PositionSource::Table { offset, may_regenerate, .. } => PositionLayout::Table {
            offset,
            may_regenerate,
            rows: config
                .max_position_embeddings
                .checked_add(offset)
                .filter(|&n| i64::try_from(n).is_ok())
                .with_context(|| format!("{architecture} max_position_embeddings plus offset {offset} must fit ONNX Int64"))?,
        },
        PositionSource::CountedSinusoidal => {
            let pad_id = config.pad_token_id
                .filter(|&id| (id as usize) < config.vocab_size && id <= i32::MAX as u32)
                .with_context(|| format!("{architecture} pad_token_id={:?} must identify a token in 0..{} and fit Int32; restore the original padding token", config.pad_token_id, config.vocab_size))?;
            ensure!(
                config.d_model >= 4
                    && config.max_position_embeddings <= i32::MAX as usize - pad_id as usize,
                "{architecture} sinusoidal positions need d_model >= 4 and max_position_embeddings + pad_token_id within Int32; restore supported dimensions"
            );
            PositionLayout::CountedSinusoidal { pad_id }
        }
    };
    let decoder_start_token_id = profile.resolve_decoder_start(config.decoder_start_token_id);
    ensure!(
        decoder_start_token_id.is_none_or(|id| (id as usize) < decoder_vocab_size),
        "{architecture} decoder_start_token_id={decoder_start_token_id:?} is outside the target vocabulary of {decoder_vocab_size} rows"
    );
    let activation = match config
        .activation_function
        .as_deref()
        .unwrap_or(profile.activation)
    {
        "gelu" => Activation::GeluErf,
        "gelu_new" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "{architecture} activation_function={other:?} is unsupported; use a checkpoint with gelu, gelu_new, relu, silu, or swish without changing its config"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "{architecture} requires original homogeneous Float32 SafeTensors explicitly declared by dtype or torch_dtype; other source precisions are not admitted"
    );
    let max_sequence_length = context_limit.map_or(config.max_position_embeddings, |limit| {
        config.max_position_embeddings.min(limit.get())
    });
    Ok(Box::new(move |source| {
        let (sequence, encoder, decoder) = definition(
            &config,
            source,
            positions,
            activation,
            profile,
            decoder_vocab_size,
        )?;
        Ok(PreparedComponents {
            sequence,
            encoder,
            decoder,
            max_sequence_length,
            vocab_size: config.vocab_size,
            decoder_vocab_size,
            decoder_start_token_id,
        })
    }))
}

fn validate_vocab(config: &Config, profile: Profile) -> Result<usize> {
    let architecture = profile.architecture;
    let target = config.decoder_vocab_size.unwrap_or(config.vocab_size);
    ensure!(
        target > 0 && i64::try_from(target).is_ok(),
        "{architecture} decoder_vocab_size={target} must be positive and fit ONNX Int64"
    );
    ensure!(
        profile.configurable_vocab
            || (config.decoder_vocab_size.is_none()
                && config.share_encoder_decoder_embeddings
                && config.tie_word_embeddings),
        "{architecture} requires tied, shared vocabulary weights; separate decoder_vocab_size or untied weights are not supported"
    );
    ensure!(
        !config.share_encoder_decoder_embeddings
            || (target == config.vocab_size && config.tie_word_embeddings),
        "{architecture} share_encoder_decoder_embeddings=true requires matching source and target vocabularies and a tied head; restore the original sharing flags"
    );
    Ok(target)
}

pub(super) fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<AffineNorm> {
    Ok(AffineNorm {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
    })
}

pub(super) fn attention(
    roles: &mut Roles<'_>,
    layer: &str,
    name: &str,
    hidden: usize,
    key_bias: bool,
) -> Result<AttentionWeights> {
    let stem = format!("{layer}.{name}");
    Ok(AttentionWeights {
        query: roles.linear(&format!("{stem}.q_proj"), hidden, hidden, true)?,
        key: roles.linear(&format!("{stem}.k_proj"), hidden, hidden, key_bias)?,
        value: roles.linear(&format!("{stem}.v_proj"), hidden, hidden, true)?,
        output: roles.linear(&format!("{stem}.out_proj"), hidden, hidden, true)?,
        norm: norm(roles, &format!("{stem}_layer_norm"), hidden)?,
    })
}

pub(super) fn layer(
    roles: &mut Roles<'_>,
    stem: &str,
    hidden: usize,
    ffn: usize,
    key_bias: bool,
) -> Result<Seq2SeqLayer> {
    Ok(Seq2SeqLayer {
        self_attention: attention(roles, stem, "self_attn", hidden, key_bias)?,
        expand: roles.linear(&format!("{stem}.fc1"), ffn, hidden, true)?,
        contract: roles.linear(&format!("{stem}.fc2"), hidden, ffn, true)?,
        ffn_norm: norm(roles, &format!("{stem}.final_layer_norm"), hidden)?,
    })
}

#[derive(Clone, Copy)]
struct InputLayout {
    hidden: usize,
    positions: PositionLayout,
    pre_norm: bool,
}

fn input(
    roles: &mut Roles<'_>,
    stem: &str,
    embedding: String,
    heads: usize,
    layout: InputLayout,
    embedding_norm_site: Option<EmbeddingNormSite>,
) -> Result<TokenInput> {
    let hidden = layout.hidden;
    Ok(TokenInput {
        embedding,
        positions: match layout.positions {
            PositionLayout::Table {
                rows,
                offset,
                may_regenerate,
            } => {
                let key = format!("{stem}.embed_positions.weight");
                if may_regenerate && !roles.source.contains_key(key.as_str()) {
                    AbsolutePositions::SequentialSinusoidal
                } else {
                    AbsolutePositions::Table {
                        weight: roles.take(&key, &[rows, hidden])?,
                        offset,
                    }
                }
            }
            PositionLayout::CountedSinusoidal { pad_id } => {
                AbsolutePositions::CountedSinusoidal { pad_id }
            }
        },
        embedding_norm: embedding_norm_site
            .map(|site| {
                norm(roles, &format!("{stem}.layernorm_embedding"), hidden).map(|p| (site, p))
            })
            .transpose()?,
        heads,
        stack_norm: if layout.pre_norm {
            StackNormalization::PreResidual {
                output: norm(roles, &format!("{stem}.layer_norm"), hidden)?,
            }
        } else {
            StackNormalization::PostResidual
        },
    })
}

pub(super) fn check_alias(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    alias: &str,
    original: &str,
    shape: [usize; 2],
    architecture: &str,
) -> Result<()> {
    if roles.source.contains_key(alias) {
        roles.omit(alias, &shape)?;
        ensure!(
            source.tensor_bytes(alias) == source.tensor_bytes(original),
            "{architecture} tied tensor {alias:?} differs from {original}; restore the original tied checkpoint"
        );
    }
    Ok(())
}

fn definition(
    config: &Config,
    set: &AdmittedSafeTensors,
    positions: PositionLayout,
    activation: Activation,
    profile: Profile,
    target_vocab: usize,
) -> Result<(AbsoluteSequence, EncoderStack, DecoderStack)> {
    let architecture = profile.architecture;
    ensure!(
        set.tensors().count() <= 16_384,
        "{architecture} checkpoint exceeds the 16384-tensor limit; select a smaller checkpoint"
    );
    let hidden = config.d_model;
    let shared = config.share_encoder_decoder_embeddings;
    let source_embedding = if shared { SHARED } else { ENCODER_EMBEDDING };
    let mut roles = Roles::new(set, source_embedding, Some(DataType::Float32))?;
    let source_embedding = roles.take(source_embedding, &[config.vocab_size, hidden])?;
    let target_shape = [target_vocab, hidden];
    let target_embedding = if shared {
        for alias in [ENCODER_EMBEDDING, DECODER_EMBEDDING] {
            check_alias(
                &mut roles,
                set,
                alias,
                &source_embedding,
                target_shape,
                architecture,
            )?;
        }
        source_embedding.clone()
    } else {
        roles.take(DECODER_EMBEDDING, &target_shape)?
    };
    let output_weight = if config.tie_word_embeddings {
        check_alias(
            &mut roles,
            set,
            OUTPUT,
            &target_embedding,
            target_shape,
            architecture,
        )?;
        target_embedding.clone()
    } else {
        roles.take(OUTPUT, &target_shape)?
    };
    let layout = InputLayout {
        positions,
        hidden,
        pre_norm: profile.pre_norm,
    };
    let encoder_input = input(
        &mut roles,
        "model.encoder",
        source_embedding,
        config.encoder_attention_heads,
        layout,
        profile.embedding_norms[0],
    )?;
    let decoder_input = input(
        &mut roles,
        "model.decoder",
        target_embedding,
        config.decoder_attention_heads,
        layout,
        profile.embedding_norms[1],
    )?;
    let encoder_layers = (0..config.encoder_layers)
        .map(|i| {
            layer(
                &mut roles,
                &format!("model.encoder.layers.{i}"),
                hidden,
                config.encoder_ffn_dim,
                true,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let decoder_layers = (0..config.decoder_layers)
        .map(|i| {
            let stem = format!("model.decoder.layers.{i}");
            Ok(CrossDecoderLayer {
                core: layer(&mut roles, &stem, hidden, config.decoder_ffn_dim, true)?,
                cross_attention: attention(&mut roles, &stem, "encoder_attn", hidden, true)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let logits_bias = if !profile.logits_bias {
        LogitsBias::None
    } else if roles.source.contains_key(LOGITS_BIAS) {
        LogitsBias::Parameter(roles.take(LOGITS_BIAS, &[1, target_vocab])?)
    } else {
        // The pinned loader allows this zero-initialized buffer to be missing.
        LogitsBias::Zero
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {architecture} tensor {name:?}; restore the original layout for the declared sharing options"
        );
    }
    Ok((
        AbsoluteSequence {
            hidden,
            embedding_scale: if config.scale_embedding.unwrap_or(profile.scale_embedding) {
                (hidden as f64).sqrt() as f32
            } else {
                1.
            },
            norm_epsilon: NORM_EPSILON,
            activation,
            tensors: roles.bindings,
        },
        EncoderStack {
            input: encoder_input,
            layers: encoder_layers,
        },
        DecoderStack {
            input: decoder_input,
            layers: decoder_layers,
            output: LinearWeights {
                weight: output_weight,
                bias: None,
                scale: None,
            },
            logits_bias,
            source: EncoderMemory::Masked,
            scale: AttentionScale::Scores,
        },
    ))
}
