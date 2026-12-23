//! LongformerModel token features, following Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
//!
//! This batch-one profile selects **zero global tokens**: it accepts `input_ids`,
//! binary `attention_mask` (0 = padding, 1 = local), and `token_type_ids`.
//! It generates positions from token IDs and returns only the source's
//! `last_hidden_state` value (the `hidden_states` port), including padded rows.
//! Explicit positions, input embeddings, task heads, and auxiliary outputs are
//! outside this route. Selecting global tokens requires a
//! separate graph contract with `global_attention_mask` and the global Q/K/V paths.
use super::{
    EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, LayerLayout, hidden_states_head, omit, qualified},
};
use crate::{config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::{
    models::encoder::{EmbeddingSumOrder, EncoderLayer, EncoderPositions},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("longformer")
    .with_encoder_order(prepare, true, EmbeddingSumOrder::PositionsThenSegments);

#[derive(Deserialize)]
#[serde(untagged)]
enum AttentionWindow {
    Uniform(usize),
    PerLayer(Vec<usize>),
}

impl Default for AttentionWindow {
    fn default() -> Self {
        Self::Uniform(512)
    }
}

fn default_hidden_act() -> String {
    "gelu".into()
}

fn default_layer_norm_eps() -> f32 {
    1e-12
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(default)]
    attention_window: AttentionWindow,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f32,
    pad_token_id: usize,
    position_embedding_type: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    attention_mode: Option<String>,
    ignore_attention_mask: Option<bool>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    pruned_heads: Option<BTreeMap<String, Vec<usize>>>,
    #[serde(default)]
    chunk_size_feed_forward: usize,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "sep_token_id")]
    _sep_token_id: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "onnx_export")]
    _onnx_export: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    ensure!(
        task == EncoderTask::Features,
        "Longformer supports only LongformerModel features in the zero-global-token profile; select the feature encoder route"
    );
    let c: Config =
        serde_json::from_slice(bytes).context("read LongformerModel zero-global-token config")?;
    ensure!(
        c.model_type == "longformer"
            && c.architectures
                .as_deref()
                .is_none_or(|a| matches!(a, [class] if class == "LongformerModel")),
        "Longformer features require model_type=\"longformer\" and exactly LongformerModel if architectures is declared; got {:?}, {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.is_decoder.unwrap_or(false)
            && !c.is_encoder_decoder.unwrap_or(false)
            && !c.add_cross_attention.unwrap_or(false)
            && !c.ignore_attention_mask.unwrap_or(false)
            && !c.output_attentions.unwrap_or(false)
            && !c.output_hidden_states.unwrap_or(false)
            && c.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
        "Longformer features require an unpruned standalone encoder using its attention mask, without auxiliary attention or hidden-state outputs"
    );
    ensure!(
        c.attention_mode
            .as_deref()
            .is_none_or(|m| m == "longformer")
            && c.position_embedding_type
                .as_deref()
                .is_none_or(|p| p == "absolute"),
        "Longformer features require original sliding-window attention and learned absolute positions; got attention_mode={:?}, position_embedding_type={:?}",
        c.attention_mode,
        c.position_embedding_type
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    // Keep source projections, masked logits, and the Float32 softmax in the
    // same precision; do not silently widen a half-precision checkpoint.
    ensure!(
        dtype == Some(DataType::Float32),
        "Longformer zero-global-token features require original Float32 tensors and explicit dtype=\"float32\" (or torch_dtype); got {dtype:?}; do not recast the checkpoint"
    );
    ensure!(
        (1..=256).contains(&c.num_hidden_layers)
            && c.num_attention_heads > 0
            && c.hidden_size.is_multiple_of(c.num_attention_heads)
            && [
                c.hidden_size,
                c.intermediate_size,
                c.vocab_size,
                c.max_position_embeddings,
                c.type_vocab_size
            ]
            .into_iter()
            .all(|n| n > 0 && i64::try_from(n).is_ok()),
        "Longformer requires 1..=256 layers and positive ONNX-sized dimensions; hidden_size={} must divide into num_attention_heads={} equal heads",
        c.hidden_size,
        c.num_attention_heads
    );
    ensure!(
        c.pad_token_id < c.vocab_size,
        "Longformer pad_token_id={} is not a token row in vocab_size={}",
        c.pad_token_id,
        c.vocab_size
    );
    let context = c
        .max_position_embeddings
        .checked_sub(c.pad_token_id + 1)
        .filter(|&n| n > 0)
        .with_context(|| {
            format!(
                "Longformer max_position_embeddings={} needs a padding row {} and at least one following learned position",
                c.max_position_embeddings, c.pad_token_id
            )
        })?;
    let windows = match c.attention_window {
        AttentionWindow::Uniform(w) => vec![w; c.num_hidden_layers],
        AttentionWindow::PerLayer(w) => w,
    };
    ensure!(
        windows.len() == c.num_hidden_layers,
        "Longformer attention_window has {} values; supply one positive even window for each of {} layers",
        windows.len(),
        c.num_hidden_layers
    );
    let max_window = windows.iter().copied().max().unwrap_or_default();
    for (layer, &w) in windows.iter().enumerate() {
        ensure!(
            w > 0 && w.is_multiple_of(2) && i64::try_from(w).is_ok(),
            "Longformer attention_window[{layer}]={w} must be a positive even ONNX-sized integer"
        );
        ensure!(
            max_window.is_multiple_of(w),
            "Longformer attention_window[{layer}]={w} must divide the largest window {max_window}; source padding to {max_window} must satisfy every layer's chunk alignment"
        );
    }
    ensure!(
        c.chunk_size_feed_forward == 0 || max_window.is_multiple_of(c.chunk_size_feed_forward),
        "Longformer chunk_size_feed_forward={} must divide the source padding alignment {max_window} for arbitrary sequence lengths, or be zero",
        c.chunk_size_feed_forward
    );
    let epsilon = c.layer_norm_eps;
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Longformer layer_norm_eps={epsilon} must be positive and finite"
    );
    let activation = match c.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "Longformer hidden_act={other:?} is unsupported; select a checkpoint with gelu, gelu_new or gelu_pytorch_tanh"
        ),
    };
    let layout = AbsoluteEncoder {
        namespace: "longformer",
        weight_prefix: "longformer",
        hidden: c.hidden_size,
        embedding_projection: None,
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context,
        token_types: Some(c.type_vocab_size),
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon,
        activation,
    };
    Ok(Box::new(move |set| {
        let hidden = layout.hidden;
        let mut def = layout.definition(
            set,
            dtype,
            LayerLayout::Attention {
                roles: &BERT_LAYERS,
                heads: c.num_attention_heads,
            },
            |roles, prefix, _| {
                // These parameters are unreachable when no queries or keys are
                // global. Validate the original keys without retaining them.
                for layer in 0..layout.layers {
                    for role in ["query_global", "key_global", "value_global"] {
                        let stem = qualified(
                            prefix,
                            &format!("encoder.layer.{layer}.attention.self.{role}"),
                        );
                        let weight = roles.take(&format!("{stem}.weight"), &[hidden, hidden])?;
                        let bias = roles.take(&format!("{stem}.bias"), &[hidden])?;
                        roles.bindings.remove(&weight);
                        roles.bindings.remove(&bias);
                    }
                }
                let pool_weight = qualified(prefix, "pooler.dense.weight");
                let pool_bias = qualified(prefix, "pooler.dense.bias");
                ensure!(
                    roles.source.contains_key(pool_weight.as_str())
                        == roles.source.contains_key(pool_bias.as_str()),
                    "Longformer has an incomplete pooler; restore both original tensors or use a pooler-free LongformerModel checkpoint"
                );
                omit(roles, &pool_weight, &[hidden, hidden])?;
                omit(roles, &pool_bias, &[hidden])?;
                Ok(hidden_states_head(hidden))
            },
        )?;
        def.layers = std::mem::take(&mut def.layers)
            .into_iter()
            .zip(windows)
            .map(|(layer, window)| match layer {
                EncoderLayer::Attention(layer) => Ok(EncoderLayer::Windowed {
                    layer,
                    radius: window / 2,
                }),
                _ => anyhow::bail!("Longformer local encoder requires attention in every layer"),
            })
            .collect::<Result<_>>()?;
        Ok((
            def,
            EncoderPositions::PaddingOffset {
                pad_id: c.pad_token_id as i64,
            },
        ))
    }))
}
