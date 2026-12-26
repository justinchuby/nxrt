//! Source binding for the original Fun-ASR-Nano audio tower.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::value_memory_encoder::{ValueMemoryEncoder, ValueMemoryLayer},
    nn::{Activation, LayerNorm, Linear, Projection3},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("fun_asr_nano")
    .with_explicit_component("import_fun_asr_nano_encoder_checkpoint");

#[derive(Deserialize)]
struct Config {
    audio_config: Audio,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Audio {
    model_type: String,
    num_mel_bins: NonZeroUsize,
    num_stacked_frames: NonZeroUsize,
    hidden_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_timestamp_prediction_layers: usize,
    num_attention_heads: NonZeroUsize,
    fsmn_kernel_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedFunAsrNanoEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub feature_width: NonZeroUsize,
    /// Caller must admit no more than this many stacked mel frames.
    pub max_frames: NonZeroUsize,
    pub output_dtype: DataType,
}

/// Import the original parent audio encoder without its adaptor or text decoder.
pub fn import_fun_asr_nano_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedFunAsrNanoEncoder> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "fun_asr_nano",
        "Fun-ASR-Nano encoder requires the original fun_asr_nano parent config"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read original Fun-ASR-Nano audio configuration")?;
    let a = cfg.audio_config;
    let depth = a.num_hidden_layers.get();
    ensure!(
        a.model_type == "fun_asr_nano_encoder"
            && a.num_timestamp_prediction_layers <= depth
            && depth <= options.graph_limits.max_nodes,
        "Fun-ASR-Nano requires its original audio encoder with valid timestamp depth and a layer count within the graph budget"
    );
    let hidden = a.hidden_size.get();
    let intermediate = a.intermediate_size.get();
    let feature_width = a
        .num_mel_bins
        .get()
        .checked_mul(a.num_stacked_frames.get())
        .filter(|&w| w >= 4 && w.is_multiple_of(2) && i64::try_from(w).is_ok())
        .and_then(NonZeroUsize::new)
        .context("Fun-ASR-Nano mel stack width must be even, at least four and fit Int64")?;
    let max_frames = NonZeroUsize::new(a.max_position_embeddings.get() - 1).context(
        "Fun-ASR-Nano max_position_embeddings must admit at least one one-based frame position",
    )?;
    let max_frames = options
        .context_limit
        .map_or(max_frames, |limit| limit.min(max_frames));
    let activation = match a.hidden_act.as_deref().unwrap_or("relu") {
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "unsupported Fun-ASR-Nano activation {other:?}; use the original ReLU encoder"
        ),
    };
    let declared = declared_dtype(a.dtype.as_deref(), a.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        "model.audio_tower.",
        "layers.0.input_layernorm.weight",
        declared,
    )?;
    let dtype = roles.dtype;
    let epsilon = a.layer_norm_eps.unwrap_or(1e-5);
    let norm = |r: &mut Roles<'_>, p: &str, w| -> Result<_> {
        Ok(LayerNorm::new(
            r.take_parameter(&format!("{p}.weight"), &[w])?,
            Some(r.take_parameter(&format!("{p}.bias"), &[w])?),
            epsilon,
            DataType::Float32,
        )?)
    };
    let linear = |r: &mut Roles<'_>, p: &str, out, input| -> Result<_> {
        Ok(Linear::new(
            r.take_parameter(&format!("{p}.weight"), &[out, input])?,
            Some(r.take_parameter(&format!("{p}.bias"), &[out])?),
            DataType::Float32,
        )?)
    };
    let split = depth - a.num_timestamp_prediction_layers;
    let layers = (0..depth)
        .map(|i| -> Result<_> {
            let key = |p: &str| format!("layers.{i}.{p}");
            let input = if i == 0 { feature_width.get() } else { hidden };
            Ok(ValueMemoryLayer {
                input_norm: norm(&mut roles, &key("input_layernorm"), input)?,
                projections: Projection3::separate(
                    linear(&mut roles, &key("self_attn.q_proj"), hidden, input)?,
                    linear(&mut roles, &key("self_attn.k_proj"), hidden, input)?,
                    linear(&mut roles, &key("self_attn.v_proj"), hidden, input)?,
                )?,
                output: linear(&mut roles, &key("self_attn.o_proj"), hidden, hidden)?,
                temporal_filter: roles.take_parameter(
                    &key("self_attn.fsmn.conv.weight"),
                    &[hidden, 1, a.fsmn_kernel_size.get()],
                )?,
                ffn_norm: norm(&mut roles, &key("post_attention_layernorm"), hidden)?,
                expand: linear(&mut roles, &key("mlp.fc1"), intermediate, hidden)?,
                contract: linear(&mut roles, &key("mlp.fc2"), hidden, intermediate)?,
                output_norm: (i + 1 == split || i + 1 == depth)
                    .then(|| norm(&mut roles, &key("final_layernorm"), hidden))
                    .transpose()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Fun-ASR-Nano audio tensor {:?}; restore the original model.audio_tower namespace",
        roles.source.keys().next()
    );
    let graph = ValueMemoryEncoder {
        input_width: feature_width,
        hidden_width: a.hidden_size,
        heads: a.num_attention_heads,
        dtype,
        activation,
        layers,
    }
    .build(options.graph_limits)
    .context("build the Fun-ASR-Nano SAN-M encoder")?;
    let (artifact, weights) = bind_component(
        "fun_asr_nano_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedFunAsrNanoEncoder {
        graph: artifact.into_parts().0,
        weights,
        feature_width,
        max_frames,
        output_dtype: dtype,
    })
}
