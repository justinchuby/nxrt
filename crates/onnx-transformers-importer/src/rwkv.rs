//! Transformers RWKV4 checkpoint roles for the one-token recurrent component.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, ImportedCheckpoint, Roles,
    absolute_seq2seq::check_alias,
    bind_component,
    config::{checkpoint_metadata_field, declared_dtype},
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::PreparedComponentDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        decoder::TaskOptions,
        dense::NormalizationKind,
        rwkv::RwkvNorm,
        rwkv_v4::{ChannelMix, Definition, Layer, TimeMix},
    },
};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};

const ARCH: &str = "RwkvForCausalLM";
const EMBEDDING: &str = "rwkv.embeddings.weight";
const OUTPUT: &str = "head.weight";

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("rwkv").with_explicit_component("import_rwkv4_step_checkpoint");

/// Import one RWKV4 token step with explicit recurrent inputs and successor outputs.
///
/// Feed prompt tokens individually in order. Seed the first invocation from the
/// returned state-group initializers, then feed each successor into the next step.
pub fn import_rwkv4_step_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let build = prepare(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let task = TaskOptions {
        context_limit: options.context_limit,
        ..TaskOptions::default()
    };
    let mut model = build(&source, task, options.graph_limits)?;
    let (component, weights) = bind_component(
        "rwkv4_step",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = component.into_parts();
    Ok(ImportedCheckpoint { model, weights })
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    #[serde(alias = "max_position_embeddings")]
    context_length: usize,
    intermediate_size: Option<usize>,
    attention_hidden_size: Option<usize>,
    layer_norm_epsilon: Option<f32>,
    rescale_every: Option<i64>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(flatten)]
    metadata: BTreeMap<String, serde_json::Value>,
}

fn parse(bytes: &[u8]) -> Result<(Config, usize)> {
    let config: Config =
        serde_json::from_slice(bytes).context("read the original RWKV4 config.json")?;
    ensure!(
        config.model_type == "rwkv",
        "expected model_type=rwkv, got {:?}; use the original RWKV4 config",
        config.model_type
    );
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|names| names.as_slice() == [ARCH]),
        "expected {ARCH}, not {:?}; supply the original causal LM checkpoint",
        config.architectures
    );
    if let Some(key) = config.metadata.keys().find(|key| {
        // Older published checkpoints include GPT-style metadata never read by RWKV4.
        !matches!(
            key.as_str(),
            "use_cache"
                | "eos_token_id"
                | "activation_function"
                | "attn_pdrop"
                | "gradient_checkpointing"
                | "is_decoder"
                | "n_positions"
                | "reorder_and_upcast_attn"
                | "resid_pdrop"
                | "scale_attn_by_inverse_layer_idx"
                | "type_vocab_size"
        ) && !checkpoint_metadata_field(key)
    }) {
        anyhow::bail!(
            "unsupported {ARCH} config field {key:?}; restore the original data-only RWKV4 configuration"
        );
    }
    let hidden = config.hidden_size;
    let inner = config
        .intermediate_size
        .or_else(|| hidden.checked_mul(4))
        .context("RWKV4 4 * hidden_size exceeds addressable width")?;
    for (field, n) in [
        ("hidden_size", hidden),
        ("intermediate_size", inner),
        ("num_hidden_layers", config.num_hidden_layers),
        ("vocab_size", config.vocab_size),
        ("context_length", config.context_length),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "{ARCH} {field}={n} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "RWKV4 num_hidden_layers={} exceeds 512; select a smaller checkpoint",
        config.num_hidden_layers
    );
    ensure!(
        config
            .attention_hidden_size
            .is_none_or(|width| width == hidden),
        "RWKV4 cached attention_hidden_size={:?} must match hidden_size={hidden}; the source initializes all cached widths from hidden_size",
        config.attention_hidden_size
    );
    let epsilon = config.layer_norm_epsilon.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "RWKV4 layer_norm_epsilon={epsilon} must be finite and positive"
    );
    ensure!(
        declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?
            == Some(DataType::Float32),
        "RWKV4 requires original homogeneous Float32 weights explicitly declared in config.json"
    );
    Ok((config, inner))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize, epsilon: f32) -> Result<RwkvNorm> {
    Ok(RwkvNorm {
        kind: NormalizationKind::Layer,
        weight: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: Some(roles.take(&format!("{stem}.bias"), &[width])?),
        epsilon,
    })
}

fn prepare(bytes: &[u8]) -> Result<PreparedComponentDecoder> {
    let (config, inner) = parse(bytes)?;
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let context = config.context_length;
    let eps = config.layer_norm_epsilon.unwrap_or(1e-5);
    let rescale = config.rescale_every.unwrap_or(6);
    let stride = usize::try_from(rescale).ok().filter(|&n| n != 0);
    let max_exponent = stride.map_or(0, |n| (config.num_hidden_layers - 1) / n);
    ensure!(
        max_exponent <= 126,
        "{ARCH} rescale_every={rescale} underflows Float32 for {} layers; supply supported rescaling geometry",
        config.num_hidden_layers
    );
    Ok(Box::new(move |source, task, limits| {
        ensure!(
            source.tensors().count() <= 16_384,
            "RWKV4 checkpoint exceeds 16384 tensors; choose a supported model"
        );
        let mut roles = Roles::new(source, EMBEDDING, Some(DataType::Float32))?;
        let shape = [vocab, hidden];
        let embedding = roles.take(EMBEDDING, &shape)?;
        let output = if config.tie_word_embeddings.unwrap_or(false) {
            check_alias(&mut roles, source, OUTPUT, EMBEDDING, shape, ARCH)?;
            embedding.clone()
        } else {
            roles.take(OUTPUT, &shape)?
        };
        let embedding_norm = norm(&mut roles, "rwkv.blocks.0.pre_ln", hidden, eps)?;
        let output_norm = norm(&mut roles, "rwkv.ln_out", hidden, 1e-5)?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                let root = format!("rwkv.blocks.{i}");
                let time = format!("{root}.attention");
                let channel = format!("{root}.feed_forward");
                let mix = |roles: &mut Roles<'_>, scope: &str, name: &str| {
                    roles.take(&format!("{scope}.time_mix_{name}"), &[1, 1, hidden])
                };
                let time_mix = TimeMix {
                    mixes: [
                        mix(&mut roles, &time, "key")?,
                        mix(&mut roles, &time, "value")?,
                        mix(&mut roles, &time, "receptance")?,
                    ],
                    first: roles.take(&format!("{time}.time_first"), &[hidden])?,
                    decay: roles.take(&format!("{time}.time_decay"), &[hidden])?,
                    projections: [
                        roles.linear(&format!("{time}.key"), hidden, hidden, false)?,
                        roles.linear(&format!("{time}.value"), hidden, hidden, false)?,
                        roles.linear(&format!("{time}.receptance"), hidden, hidden, false)?,
                    ],
                    output: roles.linear(&format!("{time}.output"), hidden, hidden, false)?,
                };
                let channel_mix = ChannelMix {
                    mixes: [
                        mix(&mut roles, &channel, "key")?,
                        mix(&mut roles, &channel, "receptance")?,
                    ],
                    key: roles.linear(&format!("{channel}.key"), inner, hidden, false)?,
                    receptance: roles.linear(
                        &format!("{channel}.receptance"),
                        hidden,
                        hidden,
                        false,
                    )?,
                    value: roles.linear(&format!("{channel}.value"), hidden, inner, false)?,
                };
                Ok(Layer {
                    input_norm: norm(&mut roles, &format!("{root}.ln1"), hidden, eps)?,
                    channel_norm: norm(&mut roles, &format!("{root}.ln2"), hidden, eps)?,
                    time: time_mix,
                    channel: channel_mix,
                    output_weight_multiplier: stride.map_or(1., |n| 2_f32.powi(-((i / n) as i32))),
                    rescale_residual: stride.is_some_and(|n| (i + 1).is_multiple_of(n)),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            roles.source.is_empty(),
            "unexpected {ARCH} tensor {:?}; restore the original RWKV4 weight roles",
            roles.source.keys().next()
        );
        let model = Definition {
            hidden,
            context,
            vocab,
            embedding,
            embedding_norm,
            output_norm,
            layers,
            output: LinearWeights {
                weight: output,
                bias: None,
                scale: None,
            },
            tensors: roles.bindings,
        };
        model
            .build(task, limits)
            .context("build the one-token RWKV4 causal decoder and its typed recurrent feedback")
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn rejects_attention_width_inconsistent_with_original_cache_shape() {
        let outcome = super::parse(
            br#"{
            "model_type":"rwkv", "architectures":["RwkvForCausalLM"],
            "hidden_size":8,"attention_hidden_size":4,"num_hidden_layers":1,
            "vocab_size":16,"context_length":32,"dtype":"float32"
        }"#,
        );
        assert!(
            outcome
                .err()
                .unwrap()
                .to_string()
                .contains("cached attention_hidden_size")
        );
    }
}
