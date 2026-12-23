use super::{
    EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, LayerLayout},
    bert::{BertHead, BertTask},
    masked_lm::BERT_HEAD,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{models::encoder::EncoderPositions, nn::Activation};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    use_tpu_fourier_optimizations: Option<bool>,
    use_fft: Option<bool>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "tpu_short_seq_length")]
    _tpu_short_seq_length: Option<IgnoredAny>,
    #[serde(rename = "actual_seq_length")]
    _actual_seq_length: Option<IgnoredAny>,
    #[serde(rename = "use_latest")]
    _use_latest: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read FNet config.json; supply the original data-only FNet config")?;
    let head = BertHead::resolve(c.architectures.as_deref(), "FNet", "FNet", task, true)?;
    let labels = head.labels(c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    ensure!(
        c.use_tpu_fourier_optimizations != Some(true) && c.use_fft != Some(false),
        "FNet requires the ordinary FFT profile; TPU-specific Fourier matrices and use_fft=false are unsupported"
    );
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "FNet {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        c.num_hidden_layers <= 512,
        "FNet num_hidden_layers={} exceeds the 512-layer import limit",
        c.num_hidden_layers
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "FNet layer_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu_new") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "FNet hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let encoder = AbsoluteEncoder {
        namespace: "fnet",
        weight_prefix: "fnet",
        hidden: c.hidden_size,
        embedding_projection: Some((c.hidden_size, "embeddings.projection")),
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon,
        activation,
    };
    let task_head = BertTask {
        head,
        task,
        labels,
        sentence_head: true,
        mask_head: &BERT_HEAD,
        geometry: (&encoder).into(),
        tied: c.tie_word_embeddings.unwrap_or(true),
        activation,
    };
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Fourier,
            |roles, prefix, embedding| task_head.bind(roles, source, prefix, embedding),
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
