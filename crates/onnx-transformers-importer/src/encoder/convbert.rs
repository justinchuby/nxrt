//! ConvBertModel feature extraction at Transformers
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{EncoderTask, PreparedEncoder, absolute::hidden_states_head};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::{
    models::{
        dense::NormalizationKind,
        encoder::{
            DynamicConvEncoderLayer, EmbeddingProjectionOrder, EmbeddingSumOrder,
            EncoderDefinition, EncoderEmbeddingProjection, EncoderFfn, EncoderLayer,
            EncoderNormPlacement, EncoderPooling, EncoderPositions, NormSpec,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("convbert")
    .with_encoder_order(prepare, true, EmbeddingSumOrder::PositionsThenSegments);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    embedding_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_ratio: usize,
    conv_kernel_size: usize,
    num_groups: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    use_cache: Option<bool>,
    chunk_size_feed_forward: Option<usize>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    pad_token_id: Option<usize>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read ConvBERT config.json; supply the original data-only ConvBertModel config")?;
    ensure!(
        c.model_type == "convbert"
            && c.architectures
                .as_deref()
                .is_none_or(|classes| matches!(classes, [class] if class == "ConvBertModel"))
            && task == EncoderTask::Features,
        "ConvBERT supports only ConvBertModel feature extraction without a task head; got model_type={:?}, architectures={:?}",
        c.model_type,
        c.architectures
    );
    for (field, value) in [
        ("is_decoder", c.is_decoder),
        ("is_encoder_decoder", c.is_encoder_decoder),
        ("add_cross_attention", c.add_cross_attention),
        ("use_cache", c.use_cache),
        ("output_attentions", c.output_attentions),
        ("output_hidden_states", c.output_hidden_states),
    ] {
        ensure!(
            value != Some(true),
            "ConvBERT {field}=true is unsupported; supply an encoder config requesting only last hidden states"
        );
    }
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|kind| kind == "absolute"),
        "ConvBERT position_embedding_type={:?} is unsupported; use the original learned absolute position table",
        c.position_embedding_type
    );
    ensure!(
        c.chunk_size_feed_forward.unwrap_or(0) == 0,
        "ConvBERT chunk_size_feed_forward={:?} is unsupported; use the ordinary unchunked feature encoder",
        c.chunk_size_feed_forward
    );
    ensure!(
        c.num_groups == 1 && c.head_ratio == 2,
        "ConvBERT requires num_groups=1 and head_ratio=2; got num_groups={}, head_ratio={}",
        c.num_groups,
        c.head_ratio
    );
    ensure!(
        c.hidden_act == "gelu",
        "ConvBERT hidden_act={:?} is unsupported; use the original exact GELU profile",
        c.hidden_act
    );
    ensure!(
        c.layer_norm_eps.is_finite() && c.layer_norm_eps > 0.,
        "ConvBERT layer_norm_eps={} must be finite and positive; restore the original epsilon",
        c.layer_norm_eps
    );
    for (field, n) in [
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
        ("embedding_size", c.embedding_size),
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "ConvBERT {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        c.pad_token_id.is_none_or(|pad| pad < c.vocab_size),
        "ConvBERT pad_token_id={:?} is out of bounds for vocab_size={}",
        c.pad_token_id,
        c.vocab_size
    );
    ensure!(
        c.num_hidden_layers <= 512,
        "ConvBERT num_hidden_layers={} exceeds the 512-layer import limit",
        c.num_hidden_layers
    );
    ensure!(
        c.num_attention_heads.is_multiple_of(2)
            && c.hidden_size.is_multiple_of(c.num_attention_heads),
        "ConvBERT requires an even num_attention_heads dividing hidden_size so the two branches fill the output; got heads={}, hidden_size={}",
        c.num_attention_heads,
        c.hidden_size
    );
    let heads = c.num_attention_heads / 2;
    let head_width = c.hidden_size / c.num_attention_heads;
    let kernel = c.conv_kernel_size;
    ensure!(
        (1..=63).contains(&kernel) && !kernel.is_multiple_of(2),
        "ConvBERT conv_kernel_size={kernel} must be odd and in 1..=63 for bounded centered windows"
    );
    let kernel_channels = heads
        .checked_mul(kernel)
        .filter(|&count| i64::try_from(count).is_ok())
        .context("ConvBERT reduced head count times conv_kernel_size must fit ONNX Int64")?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "ConvBERT currently requires original Float32 weights for Float32 eager attention and dynamic convolution parity; explicitly declare dtype=\"float32\" only if the existing SafeTensors are Float32"
    );

    Ok(Box::new(move |source| {
        const WORDS: &str = "embeddings.word_embeddings.weight";
        const PREFIXED_WORDS: &str = "convbert.embeddings.word_embeddings.weight";
        let bare = source.tensors().any(|(name, _)| name == WORDS);
        let prefixed = source.tensors().any(|(name, _)| name == PREFIXED_WORDS);
        ensure!(
            bare != prefixed,
            "ConvBERT requires exactly one original embedding key ({WORDS} or {PREFIXED_WORDS}); restore one base-model namespace"
        );
        let key = |role: &str| {
            if prefixed {
                format!("convbert.{role}")
            } else {
                role.to_owned()
            }
        };
        let mut roles = Roles::new(source, &key(WORDS), dtype)?;
        let embedding_width = c.embedding_size;
        let hidden = c.hidden_size;
        let projected = hidden / 2;
        let norm = |roles: &mut Roles<'_>, stem: &str, width| -> Result<NormSpec> {
            Ok(NormSpec {
                kind: NormalizationKind::Layer,
                weight: roles.take(&format!("{stem}.weight"), &[width])?,
                bias: Some(roles.take(&format!("{stem}.bias"), &[width])?),
                epsilon: c.layer_norm_eps,
            })
        };
        let embedding = roles.take(&key(WORDS), &[c.vocab_size, embedding_width])?;
        let token_types = roles.take(
            &key("embeddings.token_type_embeddings.weight"),
            &[c.type_vocab_size, embedding_width],
        )?;
        let position_embedding = roles.take(
            &key("embeddings.position_embeddings.weight"),
            &[c.max_position_embeddings, embedding_width],
        )?;
        roles.omit_position_ids(
            source,
            &key("embeddings.position_ids"),
            c.max_position_embeddings,
        )?;
        let embedding_norm = norm(&mut roles, &key("embeddings.LayerNorm"), embedding_width)?;
        let token_embd_proj = if embedding_width != hidden {
            Some(EncoderEmbeddingProjection {
                input_width: embedding_width,
                weights: roles.linear(&key("embeddings_project"), hidden, embedding_width, true)?,
                order: EmbeddingProjectionOrder::NormalizeThenProject,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let path = |role: &str| key(&format!("encoder.layer.{i}.{role}"));
            let attn = |role: &str| path(&format!("attention.self.{role}"));
            layers.push(EncoderLayer::DynamicConv(Box::new(
                DynamicConvEncoderLayer {
                    heads,
                    head_width,
                    kernel_size: kernel,
                    query: roles.linear(&attn("query"), projected, hidden, true)?,
                    key: roles.linear(&attn("key"), projected, hidden, true)?,
                    value: roles.linear(&attn("value"), projected, hidden, true)?,
                    depthwise_key: roles.take(
                        &attn("key_conv_attn_layer.depthwise.weight"),
                        &[hidden, 1, kernel],
                    )?,
                    pointwise_key: roles.take(
                        &attn("key_conv_attn_layer.pointwise.weight"),
                        &[projected, hidden, 1],
                    )?,
                    convolution_key_bias: roles
                        .take(&attn("key_conv_attn_layer.bias"), &[projected, 1])?,
                    kernel_projection: roles.linear(
                        &attn("conv_kernel_layer"),
                        kernel_channels,
                        projected,
                        true,
                    )?,
                    convolution_value: roles.linear(
                        &attn("conv_out_layer"),
                        projected,
                        hidden,
                        true,
                    )?,
                    output: roles.linear(&path("attention.output.dense"), hidden, hidden, true)?,
                    attention_norm: norm(&mut roles, &path("attention.output.LayerNorm"), hidden)?,
                    ffn: EncoderFfn::Plain {
                        up: roles.linear(
                            &path("intermediate.dense"),
                            c.intermediate_size,
                            hidden,
                            true,
                        )?,
                        down: roles.linear(
                            &path("output.dense"),
                            hidden,
                            c.intermediate_size,
                            true,
                        )?,
                        activation: Activation::GeluErf,
                    },
                    output_norm: norm(&mut roles, &path("output.LayerNorm"), hidden)?,
                },
            )));
        }
        ensure!(
            roles.source.is_empty(),
            "unexpected ConvBERT checkpoint tensor {:?}; supply only the original ConvBertModel base parameters",
            roles.source.keys().next()
        );
        Ok((
            EncoderDefinition {
                arch: "convbert".into(),
                hidden,
                context: c.max_position_embeddings,
                input_vocab: c.vocab_size,
                embedding,
                embedding_scale: 1.,
                token_embd_proj,
                token_types: Some(token_types),
                position_embedding: Some(position_embedding),
                embedding_norm: Some(embedding_norm),
                mask_embeddings: false,
                norm_placement: EncoderNormPlacement::PostNorm,
                per_layer_input: None,
                layers,
                first_layer_convolution: None,
                final_norm: None,
                head: hidden_states_head(hidden),
                pooling: EncoderPooling::None,
                t5_decoder: None,
                tensors: roles.bindings,
            },
            EncoderPositions::SequenceOrder,
        ))
    }))
}
