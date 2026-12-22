use super::PreparedEncoder;
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights},
        encoder::{
            EncoderDefinition, EncoderFfn, EncoderHead, EncoderLayerDefinition,
            EncoderNormPlacement, EncoderPooling, EncoderPosEncoding, EncoderQkNorm, NormSpec,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BertConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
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
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedEncoder> {
    let config: BertConfig = serde_json::from_slice(bytes)
        .context("read BERT config.json; supply the original data-only absolute-position config")?;
    let masked_lm = match config.architectures.as_deref() {
        None => false,
        Some([class]) if class == "BertModel" => false,
        Some([class]) if class == "BertForMaskedLM" => true,
        unsupported => anyhow::bail!(
            "BERT architectures {unsupported:?} are unsupported for feature extraction; supply BertModel or BertForMaskedLM"
        ),
    };
    ensure!(
        !config.is_decoder.unwrap_or(false) && !config.add_cross_attention.unwrap_or(false),
        "BERT feature extraction requires bidirectional self-attention without decoder or cross-attention settings"
    );
    ensure!(
        config
            .position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "position_embedding_type {:?} is unsupported for BERT feature extraction; use absolute positions",
        config.position_embedding_type
    );
    let activation = match config.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "hidden_act={value:?} is unsupported for BERT; supply the original GELU activation"
        ),
    };
    ensure!(
        config.layer_norm_eps.is_finite() && config.layer_norm_eps > 0.,
        "layer_norm_eps={} must be finite and positive; restore the original BERT normalization epsilon",
        config.layer_norm_eps
    );
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("vocab_size", config.vocab_size),
        ("max_position_embeddings", config.max_position_embeddings),
        ("type_vocab_size", config.type_vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "BERT {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "BERT num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "BERT hidden_size={} must divide evenly across num_attention_heads={}; restore the original head geometry",
        config.hidden_size,
        config.num_attention_heads
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(config, activation, dtype, masked_lm, source)
    }))
}

fn definition(
    config: BertConfig,
    activation: Activation,
    dtype: Option<DataType>,
    masked_lm: bool,
    set: &AdmittedSafeTensors,
) -> Result<EncoderDefinition> {
    const WORDS: &str = "embeddings.word_embeddings.weight";
    const PREFIXED_WORDS: &str = "bert.embeddings.word_embeddings.weight";
    let bare = set.tensors().any(|(name, _)| name == WORDS);
    let prefixed = set.tensors().any(|(name, _)| name == PREFIXED_WORDS);
    ensure!(
        bare != prefixed,
        "BERT requires exactly one original embedding key ({WORDS} or {PREFIXED_WORDS}); restore a single encoder namespace"
    );
    let prefix = if prefixed { "bert." } else { "" };
    let key = |role: &str| format!("{prefix}{role}");
    let mut roles = Roles::new(set, &key(WORDS), dtype)?;
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let head_width = hidden / heads;
    let intermediate = config.intermediate_size;
    let embedding = roles.take(&key(WORDS), &[config.vocab_size, hidden])?;
    let token_types = roles.take(
        &key("embeddings.token_type_embeddings.weight"),
        &[config.type_vocab_size, hidden],
    )?;
    let position = roles.take(
        &key("embeddings.position_embeddings.weight"),
        &[config.max_position_embeddings, hidden],
    )?;
    let norm = |roles: &mut Roles<'_>, path: &str| -> Result<NormSpec> {
        Ok(NormSpec {
            kind: NormalizationKind::Layer,
            weight: roles.take(&format!("{path}.weight"), &[hidden])?,
            bias: Some(roles.take(&format!("{path}.bias"), &[hidden])?),
            epsilon: config.layer_norm_eps,
        })
    };
    let embedding_norm = norm(&mut roles, &key("embeddings.LayerNorm"))?;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let path = |role: &str| key(&format!("encoder.layer.{index}.{role}"));
        layers.push(EncoderLayerDefinition {
            heads,
            kv_heads: heads,
            head_width,
            attention_scale: (head_width as f32).sqrt().recip(),
            qkv: QkvWeights::Separate {
                query: roles.linear(&path("attention.self.query"), hidden, hidden, true)?,
                key: roles.linear(&path("attention.self.key"), hidden, hidden, true)?,
                value: roles.linear(&path("attention.self.value"), hidden, hidden, true)?,
            },
            qk_norm: EncoderQkNorm::None,
            attn_out: roles.linear(&path("attention.output.dense"), hidden, hidden, true)?,
            positional: EncoderPosEncoding::None,
            symmetric_window: None,
            attn_norm: None,
            attn_post_norm: Some(norm(&mut roles, &path("attention.output.LayerNorm"))?),
            attn_norm_2: None,
            ffn_norm: None,
            ffn_post_norm: Some(norm(&mut roles, &path("output.LayerNorm"))?),
            ffn_pre_dwconv: None,
            ffn: EncoderFfn::Plain {
                up: roles.linear(&path("intermediate.dense"), intermediate, hidden, true)?,
                down: roles.linear(&path("output.dense"), hidden, intermediate, true)?,
                activation,
            },
            per_layer_embed: None,
        });
    }

    // Feature extraction deliberately omits only the task head declared by the checkpoint.
    let discard = |roles: &mut Roles<'_>, name: &str, shape: &[usize]| -> Result<()> {
        if roles.source.contains_key(name) {
            let name = roles.take(name, shape)?;
            roles.bindings.remove(&name);
        }
        Ok(())
    };
    if masked_lm {
        for (name, shape) in [
            (
                "cls.predictions.transform.dense.weight",
                &[hidden, hidden][..],
            ),
            ("cls.predictions.transform.dense.bias", &[hidden][..]),
            ("cls.predictions.transform.LayerNorm.weight", &[hidden][..]),
            ("cls.predictions.transform.LayerNorm.bias", &[hidden][..]),
            (
                "cls.predictions.decoder.weight",
                &[config.vocab_size, hidden][..],
            ),
            ("cls.predictions.decoder.bias", &[config.vocab_size][..]),
            ("cls.predictions.bias", &[config.vocab_size][..]),
        ] {
            discard(&mut roles, name, shape)?;
        }
    } else {
        discard(&mut roles, &key("pooler.dense.weight"), &[hidden, hidden])?;
        discard(&mut roles, &key("pooler.dense.bias"), &[hidden])?;
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected BERT tensor {name:?}; restore the exact declared encoder and recognized task head"
        );
    }
    Ok(EncoderDefinition {
        arch: "bert".into(),
        hidden,
        context: config.max_position_embeddings,
        input_vocab: config.vocab_size,
        embedding,
        embedding_scale: 1.,
        token_embd_proj: None,
        token_types: Some(token_types),
        position_embedding: Some(position),
        embedding_norm: Some(embedding_norm),
        norm_placement: EncoderNormPlacement::PostNorm,
        per_layer_input: None,
        layers,
        final_norm: None,
        head: EncoderHead::HiddenStates {
            projections: Vec::new(),
            output_dim: hidden,
        },
        pooling: EncoderPooling::None,
        t5_decoder: None,
        tensors: roles.bindings,
    })
}
