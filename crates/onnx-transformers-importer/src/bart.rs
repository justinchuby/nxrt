use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::absolute_seq2seq::{
        AbsoluteSeq2Seq, AffineNorm, AttentionWeights, CrossDecoderLayer, Seq2SeqLayer,
        StackNormalization, TokenInput,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const SHARED: &str = "model.shared.weight";
const LOGITS_BIAS: &str = "final_logits_bias";
// BartLearnedPositionalEmbedding.offset and torch.nn.LayerNorm defaults
// at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
const POSITION_OFFSET: usize = 2;
const NORM_EPSILON: f32 = 1e-5;

pub struct ImportedBartCheckpoint {
    pub encoder: Graph,
    pub decoder: ComponentArtifact,
    pub encoder_weights: Arc<WeightStore>,
    pub decoder_weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub decoder_start_token_id: Option<u32>,
}

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("bart")
        .with_explicit_component("import_bart_checkpoint");
pub(crate) const MBART_REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("mbart")
        .with_explicit_component("import_bart_checkpoint");

/// Import a standard-ONNX BART or mBART encoder and decoder with typed
/// self-attention feedback.
///
/// The encoder consumes `input_ids` and `attention_mask`; pass its
/// `encoder_hidden_states` and the same mask as `encoder_attention_mask` to the
/// decoder, together with the new `decoder_input_ids`, a `decoder_attention_mask`
/// spanning the cached and new tokens, and each declared past K/V tensor. Start
/// with zero-length past tensors and feed back the matching present tensors.
/// Supply all-one masks for unpadded sequences and keep each prefix within the
/// advertised context. The decoder returns logits for the new tokens only.
pub fn import_bart_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedBartCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let resolve = prepare(&bytes, options.context_limit)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prepared = resolve(&source)?;
    let encoder = prepared
        .model
        .build_encoder(options.graph_limits)
        .context("build the BART encoder; check source role shapes and graph limits")?;
    let decoder = prepared
        .model
        .build_decoder(
            NonZeroUsize::new(prepared.max_sequence_length).context(
                "BART decoder needs a positive context; restore its position configuration",
            )?,
            options.graph_limits,
        )
        .context("build the BART cached decoder; check source role shapes and graph limits")?;
    let (encoder, encoder_weights) = bind_component(
        "encoder",
        ComponentArtifact::from_graph(encoder),
        &source,
        admission.clone(),
    )?;
    let (decoder, decoder_weights) = bind_component("decoder", decoder, &source, admission)?;
    Ok(ImportedBartCheckpoint {
        encoder: encoder.into_parts().0,
        decoder,
        encoder_weights,
        decoder_weights,
        max_sequence_length: prepared.max_sequence_length,
        vocab_size: prepared.vocab_size,
        decoder_start_token_id: prepared.decoder_start_token_id,
    })
}

pub(crate) struct PreparedBartComponents {
    model: AbsoluteSeq2Seq,
    max_sequence_length: usize,
    vocab_size: usize,
    decoder_start_token_id: Option<u32>,
}

pub(crate) type PreparedBart =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<PreparedBartComponents>>;

fn enabled() -> bool {
    true
}

fn default_activation() -> String {
    "gelu".into()
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(untagged)]
enum DecoderStart {
    Explicit(Option<u32>),
    #[default]
    #[serde(skip)]
    FamilyDefault,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Bart,
    MBart,
}

impl Family {
    fn for_type(model_type: &str) -> Result<Self> {
        match model_type {
            "bart" => Ok(Self::Bart),
            "mbart" => Ok(Self::MBart),
            _ => anyhow::bail!(
                "model_type={model_type:?} is not a BART or mBART conditional generation checkpoint"
            ),
        }
    }

    fn architecture(self) -> &'static str {
        match self {
            Self::Bart => "BartForConditionalGeneration",
            Self::MBart => "MBartForConditionalGeneration",
        }
    }

    fn pre_norm(self) -> bool {
        self == Self::MBart
    }

    fn decoder_start(self, token: DecoderStart) -> Option<u32> {
        match token {
            DecoderStart::Explicit(id) => id,
            DecoderStart::FamilyDefault => (self == Self::Bart).then_some(2),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BartConfig {
    model_type: String,
    architectures: Option<Vec<String>>,
    d_model: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    decoder_ffn_dim: usize,
    #[serde(default = "default_activation")]
    activation_function: String,
    #[serde(default)]
    scale_embedding: bool,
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
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "forced_bos_token_id")]
    _forced_bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "forced_eos_token_id")]
    _forced_eos_token_id: Option<IgnoredAny>,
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
    #[serde(rename = "no_repeat_ngram_size")]
    _no_repeat_ngram_size: Option<IgnoredAny>,
    #[serde(rename = "task_specific_params")]
    _task_specific_params: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], context_limit: Option<NonZeroUsize>) -> Result<PreparedBart> {
    let config: BartConfig = serde_json::from_slice(bytes).context(
        "read BART family config.json; supply the original data-only BART or mBART config",
    )?;
    let family = Family::for_type(&config.model_type)?;
    let architecture = family.architecture();
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|classes| classes.as_slice() == [architecture])
            && config.is_encoder_decoder
            && !config.is_decoder,
        "BART family components require {architecture} and encoder-decoder mode; got model_type={:?}, architectures={:?}, is_encoder_decoder={}, is_decoder={}",
        config.model_type,
        config.architectures,
        config.is_encoder_decoder,
        config.is_decoder
    );
    ensure!(
        config.tie_word_embeddings,
        "BART family components require tie_word_embeddings=true and original model.shared.weight; untied heads are not admitted"
    );
    ensure!(
        config
            .attention_implementation
            .as_deref()
            .is_none_or(|implementation| implementation == "eager"),
        "BART _attn_implementation={:?} is unsupported; these graphs implement the pinned eager additive-mask semantics",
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
            "BART {field}={probability} must be a probability in [0, 1]; restore the original config"
        );
    }
    for (field, actual, supported) in [
        (
            "normalize_before",
            config.normalize_before,
            family.pre_norm(),
        ),
        ("normalize_embedding", config.normalize_embedding, true),
        (
            "add_final_layer_norm",
            config.add_final_layer_norm,
            family.pre_norm(),
        ),
        ("add_bias_logits", config.add_bias_logits, false),
        (
            "static_position_embeddings",
            config.static_position_embeddings,
            false,
        ),
    ] {
        ensure!(
            actual.is_none_or(|value| value == supported),
            "BART {field}={actual:?} conflicts with the pinned topology (requires {supported})"
        );
    }
    ensure!(
        config
            .extra_pos_embeddings
            .is_none_or(|n| n == POSITION_OFFSET),
        "BART extra_pos_embeddings={:?} conflicts with the pinned offset {POSITION_OFFSET}",
        config.extra_pos_embeddings
    );
    ensure!(
        config
            .num_hidden_layers
            .is_none_or(|n| n == config.encoder_layers),
        "BART num_hidden_layers={:?} conflicts with encoder_layers={}; restore the original layer counts",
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
            "BART {field}={value} must be positive and fit ONNX Int64"
        );
    }
    for (field, heads) in [
        ("encoder_attention_heads", config.encoder_attention_heads),
        ("decoder_attention_heads", config.decoder_attention_heads),
    ] {
        ensure!(
            config.d_model.is_multiple_of(heads),
            "BART {field}={heads} must divide d_model={}",
            config.d_model
        );
    }
    ensure!(
        config.encoder_layers <= 512 && config.decoder_layers <= 512,
        "BART layer counts must each be at most 512; select a smaller checkpoint"
    );
    let position_rows = config
        .max_position_embeddings
        .checked_add(POSITION_OFFSET)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("BART max_position_embeddings plus the two reserved rows must fit ONNX Int64")?;
    let decoder_start_token_id = family.decoder_start(config.decoder_start_token_id);
    ensure!(
        decoder_start_token_id.is_none_or(|id| (id as usize) < config.vocab_size),
        "BART decoder_start_token_id={decoder_start_token_id:?} is outside vocab_size={}",
        config.vocab_size
    );
    let activation = match config.activation_function.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "BART activation_function={other:?} is unsupported; use a checkpoint with gelu, gelu_new, relu, silu, or swish without changing its config"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "BART components require original homogeneous Float32 SafeTensors explicitly declared by dtype or torch_dtype; other source precisions are not admitted"
    );
    let max_sequence_length = context_limit.map_or(config.max_position_embeddings, |limit| {
        config.max_position_embeddings.min(limit.get())
    });
    Ok(Box::new(move |source| {
        Ok(PreparedBartComponents {
            model: definition(&config, source, position_rows, activation, family)?,
            max_sequence_length,
            vocab_size: config.vocab_size,
            decoder_start_token_id,
        })
    }))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<AffineNorm> {
    Ok(AffineNorm {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
    })
}

fn attention(
    roles: &mut Roles<'_>,
    layer: &str,
    name: &str,
    hidden: usize,
) -> Result<AttentionWeights> {
    let stem = format!("{layer}.{name}");
    Ok(AttentionWeights {
        query: roles.linear(&format!("{stem}.q_proj"), hidden, hidden, true)?,
        key: roles.linear(&format!("{stem}.k_proj"), hidden, hidden, true)?,
        value: roles.linear(&format!("{stem}.v_proj"), hidden, hidden, true)?,
        output: roles.linear(&format!("{stem}.out_proj"), hidden, hidden, true)?,
        norm: norm(roles, &format!("{stem}_layer_norm"), hidden)?,
    })
}

fn layer(roles: &mut Roles<'_>, stem: &str, hidden: usize, ffn: usize) -> Result<Seq2SeqLayer> {
    Ok(Seq2SeqLayer {
        self_attention: attention(roles, stem, "self_attn", hidden)?,
        expand: roles.linear(&format!("{stem}.fc1"), ffn, hidden, true)?,
        contract: roles.linear(&format!("{stem}.fc2"), hidden, ffn, true)?,
        ffn_norm: norm(roles, &format!("{stem}.final_layer_norm"), hidden)?,
    })
}

fn input(
    roles: &mut Roles<'_>,
    stem: &str,
    hidden: usize,
    position_rows: usize,
    heads: usize,
    family: Family,
) -> Result<TokenInput> {
    Ok(TokenInput {
        positions: roles.take(
            &format!("{stem}.embed_positions.weight"),
            &[position_rows, hidden],
        )?,
        norm: norm(roles, &format!("{stem}.layernorm_embedding"), hidden)?,
        heads,
        stack_norm: if family.pre_norm() {
            StackNormalization::PreResidual {
                output: norm(roles, &format!("{stem}.layer_norm"), hidden)?,
            }
        } else {
            StackNormalization::PostResidual
        },
    })
}

fn definition(
    config: &BartConfig,
    set: &AdmittedSafeTensors,
    position_rows: usize,
    activation: Activation,
    family: Family,
) -> Result<AbsoluteSeq2Seq> {
    ensure!(
        set.tensors().count() <= 16_384,
        "BART checkpoint exceeds the 16384-tensor limit; select a smaller checkpoint"
    );
    let hidden = config.d_model;
    let vocab = config.vocab_size;
    let mut roles = Roles::new(set, SHARED, Some(DataType::Float32))?;
    let embedding = roles.take(SHARED, &[vocab, hidden])?;
    for alias in [
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "lm_head.weight",
    ] {
        if roles.source.contains_key(alias) {
            roles.take(alias, &[vocab, hidden])?;
            ensure!(
                set.tensor_bytes(alias) == set.tensor_bytes(SHARED),
                "BART tied tensor {alias:?} differs from {SHARED}; restore the original tied checkpoint"
            );
            roles.bindings.remove(alias);
        }
    }
    let encoder_input = input(
        &mut roles,
        "model.encoder",
        hidden,
        position_rows,
        config.encoder_attention_heads,
        family,
    )?;
    let decoder_input = input(
        &mut roles,
        "model.decoder",
        hidden,
        position_rows,
        config.decoder_attention_heads,
        family,
    )?;
    let encoder_layers = (0..config.encoder_layers)
        .map(|i| {
            layer(
                &mut roles,
                &format!("model.encoder.layers.{i}"),
                hidden,
                config.encoder_ffn_dim,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let decoder_layers = (0..config.decoder_layers)
        .map(|i| {
            let stem = format!("model.decoder.layers.{i}");
            Ok(CrossDecoderLayer {
                core: layer(&mut roles, &stem, hidden, config.decoder_ffn_dim)?,
                cross_attention: attention(&mut roles, &stem, "encoder_attn", hidden)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // The pinned loader allows this zero-initialized buffer to be missing.
    let logits_bias = roles
        .source
        .contains_key(LOGITS_BIAS)
        .then(|| roles.take(LOGITS_BIAS, &[1, vocab]))
        .transpose()?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!("unexpected BART tensor {name:?}; restore the original tied BART layout");
    }
    Ok(AbsoluteSeq2Seq {
        hidden,
        output: LinearWeights {
            weight: embedding.clone(),
            bias: None,
            scale: None,
        },
        embedding,
        embedding_scale: if config.scale_embedding {
            (hidden as f64).sqrt() as f32
        } else {
            1.
        },
        position_offset: POSITION_OFFSET as i64,
        norm_epsilon: NORM_EPSILON,
        activation,
        encoder_input,
        encoder_layers,
        decoder_input,
        decoder_layers,
        logits_bias,
        tensors: roles.bindings,
    })
}
