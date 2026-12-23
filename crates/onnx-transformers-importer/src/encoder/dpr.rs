use super::{
    EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, LayerLayout, LayerNormNames},
};
use crate::{config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::encoder::{EncoderHead, EncoderPositions},
    nn::Activation,
};
use serde::Deserialize;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("dpr").with_encoder(prepare, true);

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    projection_dim: Option<usize>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    position_embedding_type: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    ensure!(
        task == EncoderTask::Features,
        "DPR question and context encoders return pooler_output; select the feature encoder import"
    );
    let c: Config = serde_json::from_slice(bytes)
        .context("read DPR config.json; supply the original dense DPR checkpoint")?;
    ensure!(
        c.model_type == "dpr",
        "expected DPR model_type, got {:?}",
        c.model_type
    );
    let (prefix, projection_prefix) = match c.architectures.as_deref() {
        Some([class]) if class == "DPRQuestionEncoder" => (
            "question_encoder.bert_model",
            "question_encoder.encode_proj",
        ),
        Some([class]) if class == "DPRContextEncoder" => {
            ("ctx_encoder.bert_model", "ctx_encoder.encode_proj")
        }
        _ => anyhow::bail!(
            "DPR architectures {:?} are unsupported; use a DPRQuestionEncoder or DPRContextEncoder, not a span reader",
            c.architectures
        ),
    };
    ensure!(
        !c.is_decoder.unwrap_or(false)
            && !c.add_cross_attention.unwrap_or(false)
            && c.position_embedding_type
                .as_deref()
                .is_none_or(|s| s == "absolute"),
        "DPR requires absolute positions and bidirectional self-attention; restore the original encoder config"
    );
    ensure!(
        c.output_attentions != Some(true) && c.output_hidden_states != Some(true),
        "DPR imports only pooler_output; disable optional encoder diagnostics"
    );
    for (field, n) in [
        ("vocab_size", c.vocab_size),
        ("hidden_size", c.hidden_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("intermediate_size", c.intermediate_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "DPR {field}={n} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        c.num_hidden_layers <= 512 && c.hidden_size.is_multiple_of(c.num_attention_heads),
        "DPR num_hidden_layers={} must not exceed 512 and hidden_size={} must divide across num_attention_heads={}",
        c.num_hidden_layers,
        c.hidden_size,
        c.num_attention_heads
    );
    let projection = c.projection_dim.unwrap_or(0);
    ensure!(
        i64::try_from(projection).is_ok(),
        "DPR projection_dim={projection} must fit ONNX Int64"
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "DPR layer_norm_eps={epsilon} must be finite and positive"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "DPR hidden_act={other:?} is unsupported; supply an original GELU, ReLU or SiLU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let encoder = AbsoluteEncoder {
        namespace: "dpr",
        weight_prefix: prefix,
        hidden: c.hidden_size,
        embedding_projection: None,
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: LayerNormNames::BertLegacy,
        epsilon,
        activation,
    };
    let heads = c.num_attention_heads;
    Ok(Box::new(move |source| {
        let definition = encoder.definition(source, dtype, LayerLayout::Attention { roles: &BERT_LAYERS, heads }, |roles, source_prefix, _| {
            ensure!(source_prefix == prefix, "DPR requires the original {prefix} tensor namespace; supply the checkpoint declared in architectures");
            let output = (projection != 0)
                .then(|| roles.linear(projection_prefix, projection, encoder.hidden, true))
                .transpose()?;
            Ok(EncoderHead::FirstTokenEmbedding { projection: output })
        })?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpr_rejects_reader_geometry_and_classifier_requests() {
        let bytes = br#"{"model_type":"dpr","architectures":["DPRQuestionEncoder"],"vocab_size":16,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":12,"max_position_embeddings":32,"type_vocab_size":2,"projection_dim":5}"#;
        assert!(prepare(bytes, EncoderTask::Features).is_ok());
        assert!(
            prepare(bytes, EncoderTask::SequenceClassification)
                .err()
                .unwrap()
                .to_string()
                .contains("pooler_output")
        );
        let config = std::str::from_utf8(bytes).unwrap();
        let reader = config.replace("DPRQuestionEncoder", "DPRReader");
        assert!(
            prepare(reader.as_bytes(), EncoderTask::Features)
                .err()
                .unwrap()
                .to_string()
                .contains("span reader")
        );
        let bad = config.replace("\"num_attention_heads\":2", "\"num_attention_heads\":3");
        assert!(
            prepare(bad.as_bytes(), EncoderTask::Features)
                .err()
                .unwrap()
                .to_string()
                .contains("divide")
        );
    }
}
