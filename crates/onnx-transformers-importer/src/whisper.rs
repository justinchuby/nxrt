//! Eval-only WhisperEncoder from Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use crate::{
    CONFIG, ImportOptions, bind_component, config::declared_dtype, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, KeyedTensorMetadata, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    component::TensorBinding,
    models::mel_transformer_encoder::{
        FeatureConvolution, MelTransformerEncoder, PreNormBlock, Projection,
    },
    nn::{Activation, LayerNorm},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

const INPUT: &str = "input_features";
const OUTPUT: &str = "last_hidden_state";
const STRIDES: [i64; 2] = [1, 2];
const KERNEL: usize = 3;
const PADDING: i64 = 1;
const EPSILON: f32 = 1e-5;
const FLOAT16_CLIP: f32 = 65_504. - 1_000.;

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
        .with_explicit_component("import_whisper_encoder_checkpoint");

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
    let resolve = prepare(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let encoder = resolve(&source).context("resolve original Whisper encoder tensors")?;
    let component = encoder
        .build(INPUT, OUTPUT, options.graph_limits)
        .context("build the Whisper log-mel encoder with standard ONNX opset 29")?;
    let (component, weights) = bind_component("whisper_encoder", component, &source, admission)?;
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
            | "is_encoder_decoder"
            | "return_dict"
            | "dropout"
            | "attention_dropout"
            | "activation_dropout"
            | "encoder_layerdrop"
            | "init_std"
            | "scale_embedding"
            | "vocab_size"
            | "pad_token_id"
            | "bos_token_id"
            | "eos_token_id"
            | "decoder_layers"
            | "decoder_attention_heads"
            | "decoder_ffn_dim"
            | "decoder_layerdrop"
            | "decoder_start_token_id"
            | "max_target_positions"
            | "use_cache"
            | "tie_word_embeddings"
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

pub(crate) type PreparedWhisper =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<MelTransformerEncoder>>;

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedWhisper> {
    let cfg: Config = serde_json::from_slice(bytes)
        .context("read Whisper config.json; supply the original data-only encoder configuration")?;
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
        "Whisper geometry d_model={hidden}, encoder_ffn_dim={width}, num_mel_bins={mel_bins}, encoder_layers={layers}, encoder_attention_heads={heads}, max_source_positions={positions} requires positive widths <= 16384, 1..=512 layers, evenly divided heads and at most 64 Mi attention elements per example"
    );
    let mel_frames = positions * STRIDES.iter().product::<i64>() as usize;
    let declared = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        let mut tensors = source.tensors().collect::<BTreeMap<_, _>>();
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
            "Whisper {position_key} uses {dtype:?} and config declares {declared:?}; supply original homogeneous float16, bfloat16, or explicitly declared float32 weights"
        );
        let encoder = {
            let mut take = |role: &str, shape: &[usize]| {
                parameter(&mut tensors, &format!("{prefix}{role}"), shape, dtype)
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
                "Whisper encoder tensor {key:?} has no role in the pinned encoder; restore the original checkpoint instead of discarding it"
            );
        }
        Ok(encoder)
    }))
}

fn parameter(
    tensors: &mut BTreeMap<&str, &KeyedTensorMetadata>,
    key: &str,
    shape: &[usize],
    dtype: DataType,
) -> Result<Parameter> {
    let tensor = tensors.remove(key).with_context(|| {
        format!("missing Whisper tensor {key:?}; restore its {shape:?} weights")
    })?;
    ensure!(
        tensor.shape == shape && tensor.dtype == dtype,
        "Whisper {key:?} has {:?} {:?}, expected {dtype:?} {shape:?}; restore the original checkpoint without transposing or retyping",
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

fn affine_norm(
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

fn encoder_layer(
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
