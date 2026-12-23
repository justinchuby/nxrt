//! Last-hidden-state import for the SqueezeBertModel feature profile.
//! Source: Hugging Face Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use super::{
    EncoderTask, PreparedEncoder,
    absolute::{hidden_states_head, qualified},
};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::NormalizationKind,
        encoder::{
            EmbeddingSumOrder, EncoderDefinition, EncoderLayer, EncoderNormPlacement,
            EncoderPooling, EncoderPositions, NormSpec,
            grouped_conv_encoder::{GroupedConvEncoderLayer, GroupedPointwiseConv},
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("squeezebert")
    .with_encoder_order(prepare, true, EmbeddingSumOrder::PositionsThenSegments);

const WORDS: &str = "embeddings.word_embeddings.weight";
const BASE_PREFIX: &str = "transformer";
const RESIDUAL_NORM_EPSILON: f32 = 1e-12;

fn default_groups() -> usize {
    4
}

fn default_post_attention_groups() -> usize {
    1
}

fn default_embedding_epsilon() -> f32 {
    1e-12
}

fn default_activation() -> String {
    "gelu".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    embedding_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    #[serde(default = "default_activation")]
    hidden_act: String,
    #[serde(default = "default_embedding_epsilon")]
    layer_norm_eps: f32,
    #[serde(default = "default_groups")]
    q_groups: usize,
    #[serde(default = "default_groups")]
    k_groups: usize,
    #[serde(default = "default_groups")]
    v_groups: usize,
    #[serde(default = "default_post_attention_groups")]
    post_attention_groups: usize,
    #[serde(default = "default_groups")]
    intermediate_groups: usize,
    #[serde(default = "default_groups")]
    output_groups: usize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(alias = "_attn_implementation")]
    attn_implementation: Option<String>,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read SqueezeBERT config.json; supply the original data-only model config")?;
    ensure!(
        c.model_type == "squeezebert",
        "SqueezeBERT requires model_type=squeezebert, got {:?}",
        c.model_type
    );
    ensure!(
        task == EncoderTask::Features
            && c.architectures
                .as_deref()
                .is_none_or(|a| matches!(a, [name] if name == "SqueezeBertModel")),
        "SqueezeBERT supports only SqueezeBertModel last_hidden_state feature extraction, not task heads; got architectures {:?}",
        c.architectures
    );
    ensure!(
        !c.is_decoder.unwrap_or(false) && !c.add_cross_attention.unwrap_or(false),
        "SqueezeBERT feature import requires bidirectional self-attention; disable is_decoder and add_cross_attention"
    );
    ensure!(
        c.attn_implementation.as_deref().unwrap_or("eager") == "eager"
            && c.position_embedding_type.as_deref().unwrap_or("absolute") == "absolute",
        "SqueezeBERT requires eager attention and absolute position embeddings; got attn_implementation={:?}, position_embedding_type={:?}",
        c.attn_implementation,
        c.position_embedding_type
    );
    ensure!(
        !c.output_attentions.unwrap_or(false) && !c.output_hidden_states.unwrap_or(false),
        "SqueezeBERT feature import returns last_hidden_state only; disable output_attentions and output_hidden_states"
    );
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("embedding_size", c.embedding_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "SqueezeBERT {field}={n} must be positive and fit ONNX Int64; restore the original model geometry"
        );
    }
    ensure!(
        c.num_hidden_layers <= 512,
        "SqueezeBERT num_hidden_layers={} exceeds the 512-layer import limit",
        c.num_hidden_layers
    );
    let hidden = c.hidden_size;
    let intermediate = c.intermediate_size;
    ensure!(
        c.embedding_size == hidden,
        "SqueezeBERT embedding_size={} must equal hidden_size={hidden}; the source encoder has no embedding projection",
        c.embedding_size
    );
    ensure!(
        hidden.is_multiple_of(c.num_attention_heads),
        "SqueezeBERT hidden_size={hidden} must divide evenly into num_attention_heads={}",
        c.num_attention_heads
    );
    let convs = [
        ("q_groups", c.q_groups, hidden, hidden),
        ("k_groups", c.k_groups, hidden, hidden),
        ("v_groups", c.v_groups, hidden, hidden),
        (
            "post_attention_groups",
            c.post_attention_groups,
            hidden,
            hidden,
        ),
        (
            "intermediate_groups",
            c.intermediate_groups,
            hidden,
            intermediate,
        ),
        ("output_groups", c.output_groups, intermediate, hidden),
    ];
    for (field, groups, input, output) in convs {
        ensure!(
            groups > 0 && input.is_multiple_of(groups) && output.is_multiple_of(groups),
            "SqueezeBERT {field}={groups} must be positive and divide both Conv1d channel counts (input={input}, output={output}); restore the original group geometry"
        );
    }
    let epsilon = c.layer_norm_eps;
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "SqueezeBERT layer_norm_eps={epsilon} must be finite and positive; restore the original embedding normalization epsilon"
    );
    let activation = match c.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "SqueezeBERT hidden_act={value:?} is unsupported; supply an original GELU, ReLU or SiLU model"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "SqueezeBERT feature graphs require explicitly declared original float32 weights to preserve the source compute and mask precision; got {dtype:?}. Set dtype=float32 only for an original Float32 checkpoint"
    );
    Ok(Box::new(move |source| {
        let definition = bind(
            source,
            &c,
            convs.map(|(_, n, input, output)| (n, input, output)),
            epsilon,
            activation,
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}

fn bind(
    source: &AdmittedSafeTensors,
    c: &Config,
    convs: [(usize, usize, usize); 6],
    epsilon: f32,
    activation: Activation,
) -> Result<EncoderDefinition> {
    let original_prefixed = qualified(BASE_PREFIX, WORDS);
    let bare = source.tensors().any(|(name, _)| name == WORDS);
    let prefixed = source.tensors().any(|(name, _)| name == original_prefixed);
    ensure!(
        bare != prefixed,
        "SqueezeBERT requires exactly one original embedding key ({WORDS} or {original_prefixed}); restore a single encoder namespace"
    );
    let prefix = if prefixed { BASE_PREFIX } else { "" };
    let key = |role: &str| qualified(prefix, role);
    let mut roles = Roles::new(source, &key(WORDS), Some(DataType::Float32))?;
    let hidden = c.hidden_size;
    let embedding = roles.take(&key(WORDS), &[c.vocab_size, hidden])?;
    let positions = roles.take(
        &key("embeddings.position_embeddings.weight"),
        &[c.max_position_embeddings, hidden],
    )?;
    let types = roles.take(
        &key("embeddings.token_type_embeddings.weight"),
        &[c.type_vocab_size, hidden],
    )?;
    roles.omit_position_ids(
        source,
        &key("embeddings.position_ids"),
        c.max_position_embeddings,
    )?;
    let norm = |roles: &mut Roles<'_>, stem: &str, epsilon| -> Result<NormSpec> {
        Ok(NormSpec {
            kind: NormalizationKind::Layer,
            weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: Some(roles.take(&format!("{stem}.bias"), &[hidden])?),
            epsilon,
        })
    };
    let embedding_norm = norm(&mut roles, &key("embeddings.LayerNorm"), epsilon)?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for layer in 0..c.num_hidden_layers {
        let path = |role: &str| key(&format!("encoder.layers.{layer}.{role}"));
        let mut pointwise = |role, (groups, input, output)| -> Result<GroupedPointwiseConv> {
            let stem = path(role);
            Ok(GroupedPointwiseConv {
                weight: roles.take(&format!("{stem}.weight"), &[output, input / groups, 1])?,
                bias: roles.take(&format!("{stem}.bias"), &[output])?,
                groups: groups as i64,
            })
        };
        let [q, k, v, post, up, down] = convs;
        layers.push(EncoderLayer::GroupedConv(Box::new(
            GroupedConvEncoderLayer {
                heads: c.num_attention_heads as i64,
                head_width: (hidden / c.num_attention_heads) as i64,
                query: pointwise("attention.query", q)?,
                key: pointwise("attention.key", k)?,
                value: pointwise("attention.value", v)?,
                attention_output: pointwise("post_attention.conv1d", post)?,
                up: pointwise("intermediate.conv1d", up)?,
                down: pointwise("output.conv1d", down)?,
                // The source uses its layer norm default here, not config.layer_norm_eps.
                attention_norm: norm(
                    &mut roles,
                    &path("post_attention.layernorm"),
                    RESIDUAL_NORM_EPSILON,
                )?,
                output_norm: norm(&mut roles, &path("output.layernorm"), RESIDUAL_NORM_EPSILON)?,
                activation,
            },
        )));
    }
    // The feature route deliberately exposes no pooled output. Allow a complete
    // original pooler but do not bind it into the graph.
    let pooler_weight = key("pooler.dense.weight");
    let pooler_bias = key("pooler.dense.bias");
    ensure!(
        roles.source.contains_key(pooler_weight.as_str())
            == roles.source.contains_key(pooler_bias.as_str()),
        "SqueezeBERT pooler must have both {pooler_weight:?} and {pooler_bias:?} or neither; restore the original optional pooler tensors"
    );
    roles.omit(&pooler_weight, &[hidden, hidden])?;
    roles.omit(&pooler_bias, &[hidden])?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SqueezeBERT tensor {name:?}; restore the original base encoder without task-head weights"
        );
    }
    Ok(EncoderDefinition {
        arch: "squeezebert".into(),
        hidden,
        context: c.max_position_embeddings,
        input_vocab: c.vocab_size,
        embedding,
        embedding_scale: 1.,
        token_embd_proj: None,
        token_types: Some(types),
        position_embedding: Some(positions),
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
    })
}
