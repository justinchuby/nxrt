//! Eval-only Whisper components from Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use crate::{
    CONFIG, ImportOptions, Roles,
    absolute_seq2seq::{attention, check_alias, layer, norm},
    bind_component,
    config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, KeyedTensorMetadata, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{Limits, Parameter},
    component::{ComponentArtifact, LinearWeights, TensorBinding},
    models::{
        absolute_seq2seq::{
            AbsolutePositions, AbsoluteSequence, AttentionScale, CrossDecoderLayer, DecoderStack,
            EncoderMemory, LogitsBias, StackNormalization, TokenInput,
        },
        mel_transformer_encoder::{
            FeatureConvolution, MelTransformerEncoder, PreNormBlock, Projection,
        },
    },
    nn::{Activation, LayerNorm},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) mod audioflamingo3;
pub(crate) mod moss;

const INPUT: &str = "input_features";
const OUTPUT: &str = "last_hidden_state";
const STRIDES: [i64; 2] = [1, 2];
const KERNEL: usize = 3;
const PADDING: i64 = 1;
const EPSILON: f32 = 1e-5;
const FLOAT16_CLIP: f32 = 65_504. - 1_000.;
const DECODER_EMBEDDING: &str = "model.decoder.embed_tokens.weight";
const DECODER_OUTPUT: &str = "proj_out.weight";

/// Standalone eval graph with a symbolic batch and fixed mel/frame geometry.
/// `input_features` is `[batch, mel_bins, mel_frames]` and `last_hidden_state`
/// is `[batch, source_positions, hidden_size]`, both in the encoder dtype.
/// No padding mask, feature extractor, decoder, or generation API is supplied.
pub struct ImportedWhisperEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub mel_bins: usize,
    pub mel_frames: usize,
    pub source_positions: usize,
    pub hidden_size: usize,
}

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("whisper")
        .with_explicit_component("import_whisper_checkpoint");

pub struct ImportedWhisperCheckpoint {
    pub encoder: ImportedWhisperEncoder,
    pub decoder: ComponentArtifact,
    pub decoder_weights: Arc<WeightStore>,
    pub vocab_size: usize,
    pub max_target_positions: usize,
    pub decoder_start_token_id: u32,
}

/// Import the original Float32 Whisper audio encoder and cached text decoder.
///
/// Pass the encoder's output to `encoder_hidden_states`. The decoder attends
/// to all encoded audio rows. Its `decoder_input_ids` carry only the new tokens;
/// `decoder_attention_mask` covers both cached and new tokens. Position IDs
/// follow append order. The caller supplies language/task prefixes, runs
/// sampling and timestamp policy, and keeps the prefix within the declared
/// bound. No long-form position override or audio preprocessing is performed.
pub fn import_whisper_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedWhisperCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = read_config(&bytes)?;
    let decoder = WhisperDecoder::from_config(&cfg, options.context_limit)?;
    let prepare = prepare_encoder(cfg)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "Whisper checkpoint exceeds the 16384-tensor limit; select a smaller original model"
    );
    let encoder = build_encoder(prepare, &source, admission.clone(), options.graph_limits)?;
    let (sequence, stack) = decoder.bind(&source)?;
    let component = sequence
        .build_decoder(&stack, decoder.context, options.graph_limits)
        .context("build the Whisper cached decoder with standard ONNX opset 29")?;
    let (component, weights) = bind_component("whisper_decoder", component, &source, admission)?;
    Ok(ImportedWhisperCheckpoint {
        encoder,
        decoder: component,
        decoder_weights: weights,
        vocab_size: decoder.vocab,
        max_target_positions: decoder.context.get(),
        decoder_start_token_id: decoder.start,
    })
}

/// Extract just the encoder from a local Whisper checkpoint. The caller
/// supplies normalized/padded log-mel features, not raw audio.
pub fn import_whisper_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedWhisperEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "Whisper audio encoder does not take a text context_limit; supply the checkpoint's full mel frame length"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let resolve = prepare_encoder(read_config(&bytes)?)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    build_encoder(resolve, &source, admission, options.graph_limits)
}

fn build_encoder(
    resolve: PreparedWhisper,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    limits: Limits,
) -> Result<ImportedWhisperEncoder> {
    let encoder = resolve(source).context("resolve original Whisper encoder tensors")?;
    let component = encoder
        .build(INPUT, OUTPUT, limits)
        .context("build the Whisper log-mel encoder with standard ONNX opset 29")?;
    let (component, weights) = bind_component("whisper_encoder", component, source, admission)?;
    let shape = &encoder.positions.binding().logical_shape;
    Ok(ImportedWhisperEncoder {
        graph: component.into_parts().0,
        weights,
        dtype: encoder.dtype,
        mel_bins: encoder.mel_bins,
        mel_frames: encoder.mel_frames,
        source_positions: shape[0],
        hidden_size: shape[1],
    })
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    d_model: usize,
    num_mel_bins: usize,
    max_source_positions: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    vocab_size: Option<usize>,
    decoder_layers: Option<usize>,
    decoder_attention_heads: Option<usize>,
    decoder_ffn_dim: Option<usize>,
    decoder_start_token_id: Option<u32>,
    max_target_positions: Option<usize>,
    tie_word_embeddings: Option<bool>,
    is_encoder_decoder: Option<bool>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    activation_function: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    #[serde(flatten)]
    other: BTreeMap<String, IgnoredAny>,
}

// These fields belong to the wrapper, initialization, training, or Python I/O.
// In the pinned encoder, scale_embedding is stored but never applied and
// SpecAugment is not part of its forward.
fn outside_encoder(field: &str) -> bool {
    matches!(
        field,
        "_name_or_path"
            | "transformers_version"
            | "return_dict"
            | "dropout"
            | "attention_dropout"
            | "activation_dropout"
            | "encoder_layerdrop"
            | "init_std"
            | "scale_embedding"
            | "pad_token_id"
            | "bos_token_id"
            | "eos_token_id"
            | "decoder_layerdrop"
            | "use_cache"
            | "suppress_tokens"
            | "begin_suppress_tokens"
            | "forced_decoder_ids"
            | "max_length"
            | "median_filter_width"
            | "use_weighted_layer_sum"
            | "classifier_proj_size"
            | "apply_spec_augment"
            | "mask_time_prob"
            | "mask_time_length"
            | "mask_time_min_masks"
            | "mask_feature_prob"
            | "mask_feature_length"
            | "mask_feature_min_masks"
    )
}

type PreparedWhisper = Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<MelTransformerEncoder>>;

fn read_config(bytes: &[u8]) -> Result<Config> {
    serde_json::from_slice(bytes)
        .context("read Whisper config.json; supply the original data-only Whisper configuration")
}

fn prepare_encoder(cfg: Config) -> Result<PreparedWhisper> {
    ensure!(
        cfg.model_type == "whisper",
        "Whisper audio encoder requires model_type \"whisper\", got {:?}",
        cfg.model_type
    );
    let expected_prefix = match cfg.architectures.as_deref() {
        None => None,
        Some([name]) if name == "WhisperEncoder" => Some(""),
        Some([name]) if name == "WhisperModel" => Some("encoder."),
        Some([name]) if name == "WhisperForConditionalGeneration" => Some("model.encoder."),
        other => anyhow::bail!(
            "Whisper architectures {other:?} are unsupported for encoder extraction; supply WhisperEncoder, WhisperModel, or WhisperForConditionalGeneration"
        ),
    };
    if let Some(field) = cfg.other.keys().find(|field| !outside_encoder(field)) {
        anyhow::bail!(
            "Whisper config field {field:?} is unsupported; supply an original config without custom architecture or execution overrides"
        );
    }
    ensure!(
        cfg.activation_function.as_deref().unwrap_or("gelu") == "gelu",
        "Whisper activation_function {:?} is unsupported; this eval encoder requires exact GELU (\"gelu\")",
        cfg.activation_function
    );
    ensure!(
        !cfg.output_attentions.unwrap_or(false) && !cfg.output_hidden_states.unwrap_or(false),
        "Whisper encoder exports only last_hidden_state; disable output_attentions and output_hidden_states"
    );
    let hidden = cfg.d_model;
    let heads = cfg.encoder_attention_heads;
    let layers = cfg.encoder_layers;
    let width = cfg.encoder_ffn_dim;
    let mel_bins = cfg.num_mel_bins;
    let positions = cfg.max_source_positions;
    ensure!(
        cfg.hidden_size.is_none_or(|n| n == hidden)
            && cfg.num_hidden_layers.is_none_or(|n| n == layers)
            && cfg.num_attention_heads.is_none_or(|n| n == heads)
            && cfg.num_key_value_heads.is_none_or(|n| n == heads),
        "Whisper geometry aliases disagree with d_model, encoder_layers or encoder_attention_heads; restore the original encoder dimensions"
    );
    let geometry = EncoderGeometry {
        hidden,
        heads,
        layers,
        width,
        mel_bins,
        positions,
    };
    geometry.validate("Whisper")?;
    let declared = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        let tensors = source.tensors().collect::<BTreeMap<_, _>>();
        let prefixes: Vec<_> = [
            ("", "conv1.weight"),
            ("encoder.", "encoder.conv1.weight"),
            ("model.encoder.", "model.encoder.conv1.weight"),
        ]
        .into_iter()
        .filter_map(|(prefix, key)| tensors.contains_key(key).then_some(prefix))
        .collect();
        let [prefix] = prefixes.as_slice() else {
            anyhow::bail!(
                "Whisper expected one conv1.weight namespace (root, encoder., or model.encoder.), found {prefixes:?}; restore the complete original encoder"
            );
        };
        let prefix = *prefix;
        ensure!(
            expected_prefix.is_none_or(|p| p == prefix),
            "Whisper architectures {:?} expect namespace {:?}, found {prefix:?}; restore original SafeTensors keys",
            cfg.architectures,
            expected_prefix
        );
        geometry.bind(tensors, prefix, declared, "Whisper")
    }))
}

struct EncoderGeometry {
    hidden: usize,
    heads: usize,
    layers: usize,
    width: usize,
    mel_bins: usize,
    positions: usize,
}

impl EncoderGeometry {
    fn validate(&self, family: &str) -> Result<()> {
        let Self {
            hidden,
            heads,
            layers,
            width,
            mel_bins,
            positions,
        } = *self;
        ensure!(
            (1..=16_384).contains(&hidden)
                && (1..=16_384).contains(&width)
                && (1..=16_384).contains(&mel_bins)
                && (1..=512).contains(&layers)
                && heads > 0
                && hidden.is_multiple_of(heads)
                && positions > 0
                && positions
                    .checked_pow(2)
                    .and_then(|n| n.checked_mul(heads))
                    .is_some_and(|n| n <= 64 * 1024 * 1024),
            "{family} geometry hidden={hidden}, intermediate={width}, mel_bins={mel_bins}, layers={layers}, heads={heads}, max_source_positions={positions} requires positive widths <= 16384, 1..=512 layers, evenly divided heads and at most 64 Mi attention elements per example"
        );
        Ok(())
    }

    fn bind(
        &self,
        mut tensors: BTreeMap<&str, &KeyedTensorMetadata>,
        prefix: &str,
        declared: Option<DataType>,
        family: &str,
    ) -> Result<MelTransformerEncoder> {
        let Self {
            hidden,
            heads,
            layers,
            width,
            mel_bins,
            positions,
        } = *self;
        let mel_frames = positions * STRIDES.iter().product::<i64>() as usize;
        let position_key = format!("{prefix}embed_positions.weight");
        let dtype = tensors
            .get(position_key.as_str())
            .with_context(|| {
                format!("missing {position_key:?}; restore the original position table")
            })?
            .dtype;
        ensure!(
            matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) && declared.is_none_or(|d| d == dtype)
                && (dtype != DataType::Float32 || declared == Some(dtype)),
            "{family} {position_key} uses {dtype:?} and config declares {declared:?}; supply original homogeneous float16, bfloat16, or explicitly declared float32 weights"
        );
        let encoder = {
            let mut take = |role: &str, shape: &[usize]| {
                parameter(
                    &mut tensors,
                    &format!("{prefix}{role}"),
                    shape,
                    dtype,
                    family,
                )
            };
            let mut stem = Vec::with_capacity(2);
            for (layer, input, stride) in [(1, mel_bins, STRIDES[0]), (2, hidden, STRIDES[1])] {
                stem.push(FeatureConvolution {
                    weight: take(&format!("conv{layer}.weight"), &[hidden, input, KERNEL])?,
                    bias: take(&format!("conv{layer}.bias"), &[hidden])?,
                    stride,
                    padding: PADDING,
                    activation: Activation::GeluErf,
                });
            }
            let position_table = take("embed_positions.weight", &[positions, hidden])?;
            let encoder_layers = (0..layers)
                .map(|i| encoder_layer(&mut take, i, hidden, width))
                .collect::<Result<_>>()?;
            MelTransformerEncoder {
                mel_bins,
                mel_frames,
                num_heads: heads,
                dtype,
                stem,
                positions: position_table,
                layers: encoder_layers,
                final_norm: affine_norm(&mut take, "layer_norm", hidden)?,
                block_clip: (dtype == DataType::Float16).then_some(FLOAT16_CLIP),
            }
        };
        if let Some(key) = tensors.keys().find(|key| key.starts_with(prefix)) {
            anyhow::bail!(
                "{family} encoder tensor {key:?} has no role in the pinned encoder; restore the original checkpoint instead of discarding it"
            );
        }
        Ok(encoder)
    }
}

struct WhisperDecoder {
    hidden: usize,
    layers: usize,
    heads: usize,
    inner: usize,
    vocab: usize,
    positions: usize,
    audio_positions: NonZeroUsize,
    context: NonZeroUsize,
    start: u32,
    tied: bool,
}

impl WhisperDecoder {
    fn from_config(cfg: &Config, cap: Option<NonZeroUsize>) -> Result<Self> {
        ensure!(
            cfg.architectures
                .as_deref()
                .is_none_or(|a| a == ["WhisperForConditionalGeneration"])
                && cfg.is_encoder_decoder != Some(false),
            "Whisper cached import requires a WhisperForConditionalGeneration encoder-decoder checkpoint; use the standalone encoder API for other checkpoints"
        );
        ensure!(
            declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?
                == Some(DataType::Float32),
            "Whisper cached import requires explicitly declared original Float32 weights; narrower checkpoints are only supported by the standalone encoder API"
        );
        let hidden = cfg.d_model;
        let layers = cfg.decoder_layers.context(
            "Whisper config is missing decoder_layers; restore the original decoder config",
        )?;
        let heads = cfg.decoder_attention_heads.context("Whisper config is missing decoder_attention_heads; restore the original decoder config")?;
        let inner = cfg.decoder_ffn_dim.context(
            "Whisper config is missing decoder_ffn_dim; restore the original decoder config",
        )?;
        let positions = cfg.max_target_positions.context(
            "Whisper config is missing max_target_positions; restore the original decoder config",
        )?;
        let vocab = cfg
            .vocab_size
            .context("Whisper config is missing vocab_size; restore the original decoder config")?;
        let start = cfg.decoder_start_token_id.unwrap_or(50_257);
        ensure!(
            (1..=16_384).contains(&hidden)
                && (1..=16_384).contains(&inner)
                && (1..=512).contains(&layers)
                && heads > 0
                && hidden.is_multiple_of(heads)
                && vocab > 0
                && i64::try_from(vocab).is_ok()
                && (start as usize) < vocab
                && i64::try_from(positions).is_ok(),
            "Whisper decoder geometry requires positive widths <= 16384, 1..=512 layers, evenly divided heads, Int64 vocabulary and positions, and an in-vocabulary decoder_start_token_id; got d_model={hidden}, decoder_ffn_dim={inner}, decoder_layers={layers}, decoder_attention_heads={heads}, vocab_size={vocab}, max_target_positions={positions}, decoder_start_token_id={start}"
        );
        let context = NonZeroUsize::new(cap.map_or(positions, |cap| cap.get().min(positions)))
            .context("Whisper max_target_positions must be positive; restore the original decoder context")?;
        let audio_positions = NonZeroUsize::new(cfg.max_source_positions)
            .context("Whisper max_source_positions must be positive; restore the original audio frame geometry")?;
        ensure!(
            context
                .get()
                .checked_mul(audio_positions.get().max(context.get()))
                .and_then(|n| n.checked_mul(heads))
                .is_some_and(|n| n <= 64 * 1024 * 1024),
            "Whisper decoder with {heads} heads, context {context}, and {audio_positions} encoder positions exceeds 64 Mi attention elements per example; reduce context_limit or select a smaller original model"
        );
        Ok(Self {
            hidden,
            layers,
            heads,
            inner,
            vocab,
            positions,
            audio_positions,
            context,
            start,
            tied: cfg.tie_word_embeddings.unwrap_or(true),
        })
    }

    fn bind(&self, source: &AdmittedSafeTensors) -> Result<(AbsoluteSequence, DecoderStack)> {
        let mut roles = Roles::new(source, DECODER_EMBEDDING, Some(DataType::Float32))?;
        let output_shape = [self.vocab, self.hidden];
        let embedding = roles.take(DECODER_EMBEDDING, &output_shape)?;
        let weight = if self.tied {
            check_alias(
                &mut roles,
                source,
                DECODER_OUTPUT,
                &embedding,
                output_shape,
                "WhisperForConditionalGeneration",
            )?;
            embedding.clone()
        } else {
            roles.take(DECODER_OUTPUT, &output_shape)?
        };
        let input = TokenInput {
            embedding,
            positions: AbsolutePositions::Table {
                weight: roles.take(
                    "model.decoder.embed_positions.weight",
                    &[self.positions, self.hidden],
                )?,
                offset: 0,
            },
            embedding_norm: None,
            heads: self.heads,
            stack_norm: StackNormalization::PreResidual {
                output: norm(&mut roles, "model.decoder.layer_norm", self.hidden)?,
            },
        };
        let layers = (0..self.layers)
            .map(|i| {
                let stem = format!("model.decoder.layers.{i}");
                Ok(CrossDecoderLayer {
                    core: layer(&mut roles, &stem, self.hidden, self.inner, false)?,
                    cross_attention: attention(
                        &mut roles,
                        &stem,
                        "encoder_attn",
                        self.hidden,
                        false,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(key) = roles
            .source
            .keys()
            .find(|key| !key.starts_with("model.encoder."))
        {
            anyhow::bail!(
                "Whisper tensor {key:?} has no role in this cached decoder; restore the original conditional-generation layout"
            );
        }
        Ok((
            AbsoluteSequence {
                hidden: self.hidden,
                embedding_scale: 1.,
                norm_epsilon: EPSILON,
                activation: Activation::GeluErf,
                tensors: roles.bindings,
            },
            DecoderStack {
                input,
                layers,
                output: LinearWeights {
                    weight,
                    bias: None,
                    scale: None,
                },
                logits_bias: LogitsBias::None,
                source: EncoderMemory::Unmasked {
                    positions: self.audio_positions,
                },
                scale: AttentionScale::Query,
            },
        ))
    }
}

fn parameter(
    tensors: &mut BTreeMap<&str, &KeyedTensorMetadata>,
    key: &str,
    shape: &[usize],
    dtype: DataType,
    family: &str,
) -> Result<Parameter> {
    let tensor = tensors.remove(key).with_context(|| {
        format!("missing {family} tensor {key:?}; restore its {shape:?} weights")
    })?;
    ensure!(
        tensor.shape == shape && tensor.dtype == dtype,
        "{family} {key:?} has {:?} {:?}, expected {dtype:?} {shape:?}; restore the original checkpoint without transposing or retyping",
        tensor.dtype,
        tensor.shape
    );
    Ok(Parameter::new(TensorBinding {
        name: key.into(),
        storage_dtype: tensor.dtype,
        storage_shape: tensor.shape.clone(),
        logical_shape: tensor.shape.clone(),
        packed_format: None,
    }))
}

pub(super) fn affine_norm(
    take: &mut impl FnMut(&str, &[usize]) -> Result<Parameter>,
    role: &str,
    hidden: usize,
) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        take(&format!("{role}.weight"), &[hidden])?,
        Some(take(&format!("{role}.bias"), &[hidden])?),
        EPSILON,
        DataType::Float32,
    )?)
}

pub(super) fn encoder_layer(
    take: &mut impl FnMut(&str, &[usize]) -> Result<Parameter>,
    layer: usize,
    hidden: usize,
    width: usize,
) -> Result<PreNormBlock> {
    let mut scoped = |role: &str, shape: &[usize]| take(&format!("layers.{layer}.{role}"), shape);
    let attention_norm = affine_norm(&mut scoped, "self_attn_layer_norm", hidden)?;
    let feed_forward_norm = affine_norm(&mut scoped, "final_layer_norm", hidden)?;
    let mut project = |role, output, input, bias: bool| {
        Ok::<_, anyhow::Error>(Projection {
            weight: scoped(&format!("{role}.weight"), &[output, input])?,
            bias: bias
                .then(|| scoped(&format!("{role}.bias"), &[output]))
                .transpose()?,
        })
    };
    Ok(PreNormBlock {
        attention_norm,
        query: project("self_attn.q_proj", hidden, hidden, true)?,
        key: project("self_attn.k_proj", hidden, hidden, false)?,
        value: project("self_attn.v_proj", hidden, hidden, true)?,
        attention_output: project("self_attn.out_proj", hidden, hidden, true)?,
        feed_forward_norm,
        up: project("fc1", width, hidden, true)?,
        down: project("fc2", hidden, width, true)?,
        activation: Activation::GeluErf,
    })
}
