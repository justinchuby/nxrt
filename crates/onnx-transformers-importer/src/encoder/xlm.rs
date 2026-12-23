//! Feature-only XLMModel adapter for Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
//! A monolingual model has no language table even with `use_lang_emb=true`.
//! Headed checkpoints may supply the same base module under `transformer.`.

use super::ImportedEncoderCheckpoint;
use crate::{
    CONFIG, ImportOptions, Roles, bind_component, config::declared_dtype, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::ComponentArtifact,
    models::language_embedding_encoder::{
        LanguageEmbeddingEncoderDefinition, LanguageEmbeddingEncoderLayer, LanguageEmbeddingNorm,
    },
    nn::Activation,
};
use serde::{Deserialize, Deserializer, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub use nxrt_mobius::models::language_embedding_encoder::LanguageEmbeddingEncoderPorts as XlmFeaturePorts;

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("xlm")
        .with_explicit_component("import_xlm_feature_checkpoint");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(default, deserialize_with = "present")]
    vocab_size: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    n_words: Option<usize>,
    #[serde(default, alias = "hidden_size", deserialize_with = "present")]
    emb_dim: Option<usize>,
    #[serde(default, alias = "num_attention_heads", deserialize_with = "present")]
    n_heads: Option<usize>,
    #[serde(default, alias = "num_hidden_layers", deserialize_with = "present")]
    n_layers: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    max_position_embeddings: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    pad_token_id: Option<Option<i64>>,
    #[serde(default, deserialize_with = "present")]
    pad_index: Option<Option<i64>>,
    #[serde(default, deserialize_with = "present")]
    layer_norm_eps: Option<f32>,
    #[serde(default, deserialize_with = "present")]
    dropout: Option<f32>,
    #[serde(default, deserialize_with = "present")]
    attention_dropout: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(default, deserialize_with = "present")]
    n_langs: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    is_encoder: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    gelu_activation: Option<bool>,
    #[serde(default)]
    causal: bool,
    #[serde(default)]
    sinusoidal_embeddings: bool,
    #[serde(default)]
    asm: bool,
    #[serde(default)]
    chunk_size_feed_forward: usize,
    #[serde(default)]
    is_decoder: bool,
    #[serde(default)]
    add_cross_attention: bool,
    #[serde(default)]
    output_attentions: bool,
    #[serde(default)]
    output_hidden_states: bool,
    #[serde(default)]
    pruned_heads: BTreeMap<String, Vec<usize>>,
    // Initialization, generation, tokenizer, or task-head metadata only.
    #[serde(rename = "use_lang_emb")]
    _use_lang_emb: Option<bool>,
    #[serde(rename = "bos_index")]
    _bos_index: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_index")]
    _eos_index: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "unk_index")]
    _unk_index: Option<IgnoredAny>,
    #[serde(rename = "mask_index")]
    _mask_index: Option<IgnoredAny>,
    #[serde(rename = "mask_token_id")]
    _mask_token_id: Option<IgnoredAny>,
    #[serde(rename = "lang_id")]
    _lang_id: Option<IgnoredAny>,
    #[serde(rename = "embed_init_std")]
    _embed_init_std: Option<IgnoredAny>,
    #[serde(rename = "init_std")]
    _init_std: Option<IgnoredAny>,
    #[serde(rename = "summary_type")]
    _summary_type: Option<IgnoredAny>,
    #[serde(rename = "summary_use_proj")]
    _summary_use_proj: Option<IgnoredAny>,
    #[serde(rename = "summary_activation")]
    _summary_activation: Option<IgnoredAny>,
    #[serde(rename = "summary_proj_to_labels")]
    _summary_proj_to_labels: Option<IgnoredAny>,
    #[serde(rename = "summary_first_dropout")]
    _summary_first_dropout: Option<IgnoredAny>,
    #[serde(rename = "start_n_top")]
    _start_n_top: Option<IgnoredAny>,
    #[serde(rename = "end_n_top")]
    _end_n_top: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<bool>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

type PreparedXlm =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<LanguageEmbeddingEncoderDefinition>>;

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedXlm> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read XLM config.json; supply the original monolingual feature config without custom code or unknown fields")?;
    ensure!(
        c.model_type == "xlm",
        "expected model_type=\"xlm\", got {:?}",
        c.model_type
    );
    let prefix = match c.architectures.as_deref() {
        None => "",
        Some([class]) if class == "XLMModel" => "",
        Some([class]) if class == "XLMWithLMHeadModel" => "transformer.",
        _ => bail!(
            "XLM architectures={:?} is unsupported; supply XLMModel or extract base features from XLMWithLMHeadModel",
            c.architectures
        ),
    };
    let n_langs = c.n_langs.unwrap_or(1);
    ensure!(
        n_langs == 1,
        "XLM n_langs={n_langs} is unsupported; supply a monolingual checkpoint (n_langs=1)"
    );
    ensure!(
        c.is_encoder.unwrap_or(true) && !c.causal && !c.is_decoder && !c.add_cross_attention,
        "XLM feature extraction requires is_encoder=true, causal=false, is_decoder=false and add_cross_attention=false"
    );
    ensure!(
        !c.sinusoidal_embeddings && !c.asm,
        "XLM learned-absolute features require sinusoidal_embeddings=false and the supported checkpoint profile asm=false"
    );
    ensure!(
        c.chunk_size_feed_forward == 0 && c.pruned_heads.is_empty(),
        "XLM chunked feed-forward or pruned attention heads are unsupported; use chunk_size_feed_forward=0 and an empty pruned_heads map"
    );
    ensure!(
        !c.output_attentions && !c.output_hidden_states,
        "XLM feature graph returns only the final hidden state; set output_attentions=false and output_hidden_states=false"
    );
    for (field, value) in [
        ("dropout", c.dropout),
        ("attention_dropout", c.attention_dropout),
    ] {
        ensure!(
            value.is_none_or(|value| (0.0..=1.0).contains(&value)),
            "XLM {field}={value:?} must lie in [0, 1]; restore the evaluation checkpoint config"
        );
    }

    ensure!(
        c.vocab_size.zip(c.n_words).is_none_or(|(a, b)| a == b),
        "XLM vocab_size and legacy n_words disagree; declare the original vocabulary consistently"
    );
    ensure!(
        c.pad_token_id.zip(c.pad_index).is_none_or(|(a, b)| a == b),
        "XLM pad_token_id and legacy pad_index disagree; declare the original padding token consistently"
    );
    let vocab = c.vocab_size.or(c.n_words).unwrap_or(30145);
    let hidden = c.emb_dim.unwrap_or(2048);
    let heads = c.n_heads.unwrap_or(16);
    let layers = c.n_layers.unwrap_or(12);
    let positions = c.max_position_embeddings.unwrap_or(512);
    let pad_id = c.pad_token_id.or(c.pad_index).unwrap_or(Some(2));
    let pad_id = pad_id
        .filter(|&pad| usize::try_from(pad).is_ok_and(|pad| pad < vocab))
        .with_context(|| {
            format!("XLM pad_token_id={pad_id:?} must be an integer in [0, {vocab})")
        })?;
    let intermediate = hidden
        .checked_mul(4)
        .context("XLM FFN width (4 * emb_dim) overflows; restore the original model geometry")?;
    for (field, value) in [
        ("emb_dim", hidden),
        ("4 * emb_dim", intermediate),
        ("n_layers", layers),
        ("n_heads", heads),
        ("vocab_size", vocab),
        ("max_position_embeddings", positions),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "XLM {field}={value} must be a positive Int64 dimension"
        );
    }
    ensure!(
        layers <= 512,
        "XLM n_layers={layers} exceeds the 512-layer import limit"
    );
    ensure!(
        hidden.is_multiple_of(heads),
        "XLM emb_dim={hidden} must divide evenly across n_heads={heads}"
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.0,
        "XLM layer_norm_eps={epsilon} must be finite and positive"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "XLM feature inference supports explicitly declared float32 only; use an original FP32 checkpoint with dtype or torch_dtype=\"float32\" (no conversion)"
    );
    let activation = if c.gelu_activation.unwrap_or(true) {
        Activation::GeluErf
    } else {
        Activation::Relu
    };

    Ok(Box::new(move |source| {
        let key = |name| format!("{prefix}{name}");
        let words = key("embeddings.weight");
        let mut roles = Roles::new(source, &words, dtype)?;
        let token_embedding = roles.take(&words, &[vocab, hidden])?;
        let position_embedding =
            roles.take(&key("position_embeddings.weight"), &[positions, hidden])?;
        roles.omit_position_ids(source, &key("position_ids"), positions)?;
        let embedding_norm = bind_norm(&mut roles, &key("layer_norm_emb"), hidden)?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let attention = format!("{prefix}attentions.{i}");
            let ffn = format!("{prefix}ffns.{i}");
            blocks.push(LanguageEmbeddingEncoderLayer {
                query: roles.linear(&format!("{attention}.q_lin"), hidden, hidden, true)?,
                key: roles.linear(&format!("{attention}.k_lin"), hidden, hidden, true)?,
                value: roles.linear(&format!("{attention}.v_lin"), hidden, hidden, true)?,
                attention_output: roles.linear(
                    &format!("{attention}.out_lin"),
                    hidden,
                    hidden,
                    true,
                )?,
                attention_norm: bind_norm(&mut roles, &format!("{prefix}layer_norm1.{i}"), hidden)?,
                ffn_up: roles.linear(&format!("{ffn}.lin1"), intermediate, hidden, true)?,
                ffn_down: roles.linear(&format!("{ffn}.lin2"), hidden, intermediate, true)?,
                ffn_norm: bind_norm(&mut roles, &format!("{prefix}layer_norm2.{i}"), hidden)?,
            });
        }
        if !prefix.is_empty() {
            roles.omit("pred_layer.proj.weight", &[vocab, hidden])?;
            roles.omit("pred_layer.proj.bias", &[vocab])?;
        }
        if let Some(name) = roles.source.keys().next() {
            bail!(
                "unsupported XLM tensor {name:?}; restore original XLMModel tensors under the declared architecture namespace"
            );
        }
        Ok(LanguageEmbeddingEncoderDefinition {
            hidden,
            intermediate,
            heads,
            vocab,
            positions,
            pad_id,
            epsilon,
            activation,
            token_embedding,
            position_embedding,
            embedding_norm,
            layers: blocks,
            tensors: roles.bindings,
        })
    }))
}

fn bind_norm(roles: &mut Roles<'_>, stem: &str, hidden: usize) -> Result<LanguageEmbeddingNorm> {
    Ok(LanguageEmbeddingNorm {
        scale: roles.take(&format!("{stem}.weight"), &[hidden])?,
        bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
    })
}

/// Import the final `XLMModel` hidden state for nonempty batch-one token IDs.
///
/// The supported profile is an explicitly declared Float32 monolingual
/// bidirectional encoder with learned absolute positions. A headed checkpoint
/// may supply the base weights; this entry point never emits LM logits.
/// With no mask port, a length equal to the number of non-pad IDs keeps a
/// prefix, including any pad IDs inside that prefix. An explicit Int64 mask
/// instead controls key visibility (nonzero) and scales every output row after
/// the embedding and each block. Optional Int64 segment IDs use the *token*
/// table, and optional Int64 positions override the default `[0, 1, ...]`.
/// To supply a custom length, pass its prefix through the explicit mask port.
/// All optional ports are chosen when building the graph, not at inference.
/// There are no language, pre-embedded input, cache, or auxiliary output ports.
pub fn import_xlm_feature_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    ports: XlmFeaturePorts,
) -> Result<ImportedEncoderCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let resolve = prepare(&bytes)
        .with_context(|| format!("resolve XLM config in {}", directory.display()))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "XLM checkpoint exceeds the 16384-tensor limit; select a supported encoder"
    );
    let mut model = resolve(&source)?
        .build(ports, options.context_limit, options.graph_limits)
        .context("build XLM features; verify original tensor roles, geometry, and graph limits")?;
    let (graph, weights) = bind_component(
        "encoder",
        ComponentArtifact::from_graph(model.graph),
        &source,
        admission,
    )?;
    model.graph = graph.into_parts().0;
    Ok(ImportedEncoderCheckpoint { model, weights })
}
