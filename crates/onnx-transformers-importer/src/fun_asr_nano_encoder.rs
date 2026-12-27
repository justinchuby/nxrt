//! Source binding for the original Fun-ASR-Nano audio tower.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::value_memory_encoder::{AudioAdaptor, ValueMemoryEncoder, ValueMemoryLayer},
    nn::{Activation, LayerNorm, Linear, Projection3},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod text;
pub use text::{ImportedFunAsrNanoText, import_fun_asr_nano_text_checkpoint};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("fun_asr_nano")
    .with_explicit_component("import_fun_asr_nano_audio_checkpoint");
pub(crate) const ENCODER_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("fun_asr_nano_encoder")
        .with_explicit_component("import_fun_asr_nano_encoder_checkpoint");

#[derive(Deserialize)]
struct Config {
    audio_config: Audio,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct AdaptorConfig {
    adaptor_config: Adaptor,
    audio_config: HiddenWidth,
    text_config: HiddenWidth,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct HiddenWidth {
    hidden_size: NonZeroUsize,
}

#[derive(Deserialize)]
struct Adaptor {
    hidden_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    projector_hidden_size: NonZeroUsize,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    projector_hidden_act: Option<String>,
}

#[derive(Deserialize)]
struct Audio {
    architectures: Option<Vec<String>>,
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

/// Import the standalone or nested audio encoder without its adaptor or text decoder.
pub fn import_fun_asr_nano_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedFunAsrNanoEncoder> {
    import_audio(directory, admission, options, false)
}

/// Import stacked mel to raw encoder states and packed audio embeddings.
pub fn import_fun_asr_nano_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedFunAsrNanoEncoder> {
    import_audio(directory, admission, options, true)
}

fn import_audio(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    with_adaptor: bool,
) -> Result<ImportedFunAsrNanoEncoder> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let (a, parent_dtype, namespace) = match identity.model_type.as_str() {
        "fun_asr_nano" => {
            let cfg: Config = serde_json::from_slice(&bytes)
                .context("read original Fun-ASR-Nano parent audio configuration")?;
            (
                cfg.audio_config,
                declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
                "model.audio_tower.",
            )
        }
        "fun_asr_nano_encoder" if !with_adaptor => {
            let a: Audio = serde_json::from_slice(&bytes)
                .context("read original standalone Fun-ASR-Nano encoder configuration")?;
            ensure!(
                a.architectures
                    .as_deref()
                    .is_none_or(|a| a == ["FunAsrNanoEncoder"]),
                "standalone Fun-ASR-Nano audio must declare FunAsrNanoEncoder; restore the original config"
            );
            (a, None, "")
        }
        other if with_adaptor => anyhow::bail!(
            "Fun-ASR-Nano audio with adaptor requires the fun_asr_nano parent, got {other:?}; supply the checkpoint with the adaptor"
        ),
        other => anyhow::bail!(
            "Fun-ASR-Nano encoder cannot read model_type {other:?}; supply the original fun_asr_nano_encoder or fun_asr_nano config"
        ),
    };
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
    let declared = declared_dtype(a.dtype.as_deref(), a.torch_dtype.as_deref())?.or(parent_dtype);
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        namespace,
        "layers.0.input_layernorm.weight",
        declared,
    )?;
    let dtype = roles.dtype;
    let epsilon = a.layer_norm_eps.unwrap_or(1e-5);
    let split = depth - a.num_timestamp_prediction_layers;
    let layers = (0..depth)
        .map(|i| {
            let input = if i == 0 { feature_width.get() } else { hidden };
            bind_layer(
                &mut roles,
                i,
                [input, hidden, intermediate],
                epsilon,
                Some(a.fsmn_kernel_size),
                i + 1 == split || i + 1 == depth,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Fun-ASR-Nano audio tensor {:?}; restore the original model.audio_tower namespace",
        roles.source.keys().next()
    );
    let encoder = ValueMemoryEncoder {
        input_width: feature_width,
        hidden_width: a.hidden_size,
        heads: a.num_attention_heads,
        dtype,
        activation,
        layers,
    };
    let (graph, name) = if with_adaptor {
        let (stack, [up, down]) = bind_adaptor(&bytes, &source, options.graph_limits.max_nodes)?;
        let adaptor = AudioAdaptor {
            stack: &stack,
            projection: [&up, &down],
            activation: Activation::Relu,
        };
        (
            encoder
                .build_with_adaptor(&adaptor, options.graph_limits)
                .context("compose the Fun-ASR-Nano encoder and adaptor")?,
            "fun_asr_nano_audio",
        )
    } else {
        (
            encoder
                .build(options.graph_limits)
                .context("build the Fun-ASR-Nano SAN-M encoder")?,
            "fun_asr_nano_encoder",
        )
    };
    let (artifact, weights) = bind_component(
        name,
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

fn linear(r: &mut Roles<'_>, p: &str, out: usize, input: usize) -> Result<Linear> {
    Ok(Linear::new(
        r.take_parameter(&format!("{p}.weight"), &[out, input])?,
        Some(r.take_parameter(&format!("{p}.bias"), &[out])?),
        DataType::Float32,
    )?)
}

fn bind_layer(
    roles: &mut Roles<'_>,
    i: usize,
    [input, hidden, inner]: [usize; 3],
    epsilon: f32,
    kernel: Option<NonZeroUsize>,
    output_norm: bool,
) -> Result<ValueMemoryLayer> {
    let key = |p: &str| format!("layers.{i}.{p}");
    let norm = |r: &mut Roles<'_>, p: &str, w| -> Result<_> {
        let p = key(p);
        Ok(LayerNorm::new(
            r.take_parameter(&format!("{p}.weight"), &[w])?,
            Some(r.take_parameter(&format!("{p}.bias"), &[w])?),
            epsilon,
            DataType::Float32,
        )?)
    };
    Ok(ValueMemoryLayer {
        input_norm: norm(roles, "input_layernorm", input)?,
        projections: Projection3::separate(
            linear(roles, &key("self_attn.q_proj"), hidden, input)?,
            linear(roles, &key("self_attn.k_proj"), hidden, input)?,
            linear(roles, &key("self_attn.v_proj"), hidden, input)?,
        )?,
        output: linear(roles, &key("self_attn.o_proj"), hidden, hidden)?,
        temporal_filter: kernel
            .map(|k| {
                roles.take_parameter(&key("self_attn.fsmn.conv.weight"), &[hidden, 1, k.get()])
            })
            .transpose()?,
        ffn_norm: norm(roles, "post_attention_layernorm", hidden)?,
        expand: linear(roles, &key("mlp.fc1"), inner, hidden)?,
        contract: linear(roles, &key("mlp.fc2"), hidden, inner)?,
        output_norm: output_norm
            .then(|| norm(roles, "final_layernorm", hidden))
            .transpose()?,
    })
}

/// Import the original audio adaptor, packing valid encoded rows into
/// `audio_embeds` in batch-major, time-major order.
pub fn import_fun_asr_nano_adaptor_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Fun-ASR-Nano adaptor uses the encoder frame bound, not a context_limit override"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "fun_asr_nano",
        "Fun-ASR-Nano adaptor requires the original fun_asr_nano parent config"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (stack, [up, down]) = bind_adaptor(&bytes, &source, options.graph_limits.max_nodes)?;
    let graph = AudioAdaptor {
        stack: &stack,
        projection: [&up, &down],
        activation: Activation::Relu,
    }
    .build(options.graph_limits)
    .context("build the Fun-ASR-Nano audio adaptor and valid-frame packing")?;
    let (artifact, weights) = bind_component(
        "fun_asr_nano_adaptor",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

fn bind_adaptor(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    max_nodes: usize,
) -> Result<(ValueMemoryEncoder, [Linear; 2])> {
    let cfg: AdaptorConfig = serde_json::from_slice(bytes)
        .context("read original Fun-ASR-Nano adaptor configuration")?;
    let a = cfg.adaptor_config;
    let h = a.hidden_size.get();
    let inner = a.intermediate_size.get();
    let depth = a.num_hidden_layers.get();
    ensure!(
        a.hidden_size == cfg.text_config.hidden_size && depth <= max_nodes,
        "Fun-ASR-Nano adaptor requires the original text width and a layer count within the graph budget"
    );
    ensure!(
        a.hidden_act.as_deref().unwrap_or("relu") == "relu"
            && a.projector_hidden_act.as_deref().unwrap_or("relu") == "relu",
        "Fun-ASR-Nano adaptor supports the original ReLU projection and FFN"
    );
    let declared = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    let mut roles = Roles::in_namespace(
        source,
        "model.multi_modal_projector.",
        "linear_1.weight",
        declared,
    )?;
    let middle = a.projector_hidden_size.get();
    let up = linear(
        &mut roles,
        "linear_1",
        middle,
        cfg.audio_config.hidden_size.get(),
    )?;
    let down = linear(&mut roles, "linear_2", h, middle)?;
    let epsilon = a.layer_norm_eps.unwrap_or(1e-5);
    let layers = (0..depth)
        .map(|i| bind_layer(&mut roles, i, [h, h, inner], epsilon, None, false))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Fun-ASR-Nano adaptor tensor {:?}; restore the original model.multi_modal_projector namespace",
        roles.source.keys().next()
    );
    let stack = ValueMemoryEncoder {
        input_width: a.hidden_size,
        hidden_width: a.hidden_size,
        heads: a.num_attention_heads,
        dtype: roles.dtype,
        activation: Activation::Relu,
        layers,
    };
    Ok((stack, [up, down]))
}
