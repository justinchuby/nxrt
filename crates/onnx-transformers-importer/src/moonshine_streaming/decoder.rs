use super::{
    Encoder,
    encoder::bind_encoder,
    memory::{bind_memory, decoder_roles, memory_geometry},
    read_config_and_bytes,
};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        dense::{Rotary, RotaryLayout},
        rotary_cross_decoder::{DecoderAttention, RotaryCrossBlock, RotaryCrossDecoder},
    },
    nn::{Activation, LayerNorm, Linear, ProjectionPair},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct DecoderConfig {
    architectures: Option<Vec<String>>,
    vocab_size: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    num_key_value_heads: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    attention_bias: Option<bool>,
    hidden_act: Option<String>,
    rope_parameters: Option<RotaryConfig>,
    pad_head_dim_to_multiple_of: Option<NonZeroUsize>,
    tie_word_embeddings: Option<bool>,
}

#[derive(Deserialize)]
struct RotaryConfig {
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

pub struct ImportedMoonshineStreamingDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub max_audio_frames: usize,
    pub encoder_width: usize,
}

/// Import Moonshine Streaming text logits for a whole prefix, without a KV cache.
/// Feed Int64 `input_ids` and binary Int64 `attention_mask`, plus Float32
/// `encoder_hidden_states` and Boolean `encoder_attention_mask` from the acoustic encoder.
pub fn import_moonshine_streaming_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingDecoder> {
    import_decoder(directory, admission, options, false)
}

/// Import chunked Moonshine Streaming decoding with one opaque self-attention
/// history per layer. Feed Int64 `input_ids` and absolute `position_ids`,
/// and Boolean `attention_mask` of shape `[batch, 1, chunk, history_after_append]`.
/// The mask must be causal and expose at least one key per query. Initialize
/// `past.{layer}` with empty history, then feed back `present.{layer}`.
/// The Float32 acoustic states and Boolean acoustic mask are unchanged.
pub fn import_moonshine_streaming_decoder_with_history_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingDecoder> {
    import_decoder(directory, admission, options, true)
}

fn import_decoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    history: bool,
) -> Result<ImportedMoonshineStreamingDecoder> {
    let BoundDecoder {
        decoder,
        source,
        positions,
        encoder_width,
        ..
    } = bind_decoder(directory, admission.clone(), options)?;
    let graph = if history {
        decoder.build_with_history(options.graph_limits)
    } else {
        decoder.build(options.graph_limits)
    }
    .context("build the Moonshine Streaming decoder logits graph")?;
    let (artifact, weights) = bind_component(
        "moonshine_streaming_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingDecoder {
        graph: artifact.into_parts().0,
        weights,
        max_audio_frames: positions,
        encoder_width,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |n| n.get().min(positions)),
    })
}

pub struct ImportedMoonshineStreamingProjectedDecoder {
    pub memory_graph: Graph,
    pub memory_weights: Arc<WeightStore>,
    pub decoder: ImportedMoonshineStreamingDecoder,
}

/// Import an acoustic projection graph and a chunked decoder that reuses its outputs.
/// Run `memory_graph` once per `encoder_hidden_states` tensor. Supply all
/// `cross.{layer}.key` and `cross.{layer}.value` outputs to every decoder
/// invocation instead of the raw acoustic states. The acoustic mask, positions,
/// causal mask, and opaque self-attention histories are unchanged.
pub fn import_moonshine_streaming_projected_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingProjectedDecoder> {
    let BoundDecoder {
        decoder,
        source,
        positions,
        encoder_width,
        ..
    } = bind_decoder(directory, admission.clone(), options)?;
    let [memory, incremental] = decoder
        .build_with_projected_memory(options.graph_limits)
        .context("build the Moonshine Streaming acoustic projections and chunk decoder")?;
    let (memory, memory_weights) = bind_component(
        "moonshine_streaming_acoustic_projections",
        ComponentArtifact::from_graph(memory),
        &source,
        admission.clone(),
    )?;
    let (incremental, weights) = bind_component(
        "moonshine_streaming_projected_decoder",
        ComponentArtifact::from_graph(incremental),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingProjectedDecoder {
        memory_graph: memory.into_parts().0,
        memory_weights,
        decoder: ImportedMoonshineStreamingDecoder {
            graph: incremental.into_parts().0,
            weights,
            max_audio_frames: positions,
            encoder_width,
            max_sequence_length: options
                .context_limit
                .map_or(positions, |n| n.get().min(positions)),
        },
    })
}

pub struct ImportedMoonshineStreamingWaveformLogits {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sample_rate: usize,
    pub frame_samples: usize,
    pub max_audio_frames: usize,
    pub max_sequence_length: usize,
}

/// Import an offline whole-prefix graph directly from prepared waveforms to logits.
/// Feed Float32 `input_values` and binary Int64 `audio_sample_mask` padded to
/// a positive multiple of `frame_samples`, plus Int64 `input_ids` and binary
/// Int64 `attention_mask` for the decoder prefix.
pub fn import_moonshine_streaming_waveform_logits_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingWaveformLogits> {
    let BoundDecoder {
        decoder,
        source,
        positions,
        encoder_config,
        ..
    } = bind_decoder(directory, admission.clone(), options)?;
    let framing = encoder_config.framing()?;
    let encoder = bind_encoder(&encoder_config, &framing, &source)?;
    let graph = decoder
        .build_from_waveform(&encoder, options.graph_limits)
        .context("compose the Moonshine Streaming waveform-to-logits graph")?;
    let (artifact, weights) = bind_component(
        "moonshine_streaming_waveform_logits",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingWaveformLogits {
        graph: artifact.into_parts().0,
        weights,
        sample_rate: framing.sample_rate,
        frame_samples: framing.frame_samples,
        max_audio_frames: positions,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |n| n.get().min(positions)),
    })
}

pub struct ImportedMoonshineStreamingSelfAttention {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
}

/// Import one decoder layer's self-attention as a single stateful graph.
/// Supply Float32 `hidden_states` `[batch, chunk, hidden]`, Int64
/// `position_ids` `[batch, chunk]`, opaque `past` and a Boolean
/// `attention_mask` `[batch, 1, chunk, total]` with at least one visible key
/// per query. Returns `attention_update` before the residual and `present`.
pub fn import_moonshine_streaming_self_attention_checkpoint(
    directory: &Path,
    layer: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingSelfAttention> {
    ensure!(
        options.context_limit.is_none(),
        "Moonshine Streaming layer attention takes its history capacity from the state owner; omit context_limit"
    );
    let bound = bind_decoder(directory, admission.clone(), options)?;
    let graph = bound
        .decoder
        .build_self_attention(layer, options.graph_limits)
        .with_context(|| format!("build Moonshine Streaming self-attention for layer {layer}"))?;
    let (component, weights) = bind_component(
        "moonshine_streaming_self_attention",
        ComponentArtifact::from_graph(graph),
        &bound.source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingSelfAttention {
        graph: component.into_parts().0,
        weights,
    })
}

struct BoundDecoder {
    decoder: RotaryCrossDecoder,
    source: AdmittedSafeTensors,
    positions: usize,
    encoder_width: usize,
    encoder_config: Encoder,
}

fn bind_decoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<BoundDecoder> {
    let (config, bytes) = read_config_and_bytes(directory)?;
    let [positions, encoder_width, hidden] = memory_geometry(&config)?;
    let encoder_config = config
        .encoder_config
        .context("Moonshine Streaming parent needs its original encoder_config")?;
    let cfg: DecoderConfig =
        serde_json::from_slice(&bytes).context("read Moonshine Streaming text decoder geometry")?;
    ensure!(
        cfg.architectures.as_deref().is_none_or(
            |a| matches!(a, [name] if name == "MoonshineStreamingForConditionalGeneration")
        ),
        "Moonshine Streaming logits require a conditional-generation checkpoint, got {:?}",
        cfg.architectures
    );
    let query_heads = cfg
        .num_attention_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    let kv_heads = cfg.num_key_value_heads.unwrap_or(query_heads);
    ensure!(
        query_heads.get().is_multiple_of(kv_heads.get()),
        "Moonshine Streaming decoder num_attention_heads={query_heads} must be divisible by num_key_value_heads={kv_heads}"
    );
    let head_dim = cfg.head_dim.map_or(hidden / query_heads, NonZeroUsize::get);
    ensure!(
        cfg.pad_head_dim_to_multiple_of
            .is_none_or(|n| head_dim.is_multiple_of(n.get())),
        "Moonshine Streaming decoder head padding changes the attention geometry; supply a checkpoint with unpadded heads"
    );
    let width = |heads: NonZeroUsize| {
        heads.get().checked_mul(head_dim)
        .filter(|&w| w > 0 && i64::try_from(w).is_ok())
        .context("Moonshine Streaming decoder head geometry must give a positive Int64 projection width")
    };
    let [q, kv] = [width(query_heads)?, width(kv_heads)?];
    let (base, fraction) = if let Some(r) = cfg.rope_parameters {
        ensure!(
            r.rope_type.as_deref().is_none_or(|kind| kind == "default"),
            "Moonshine Streaming decoder requires default RoPE, got {:?}",
            r.rope_type
        );
        (
            r.rope_theta.unwrap_or(10_000.),
            r.partial_rotary_factor.unwrap_or(1.),
        )
    } else {
        (10_000., 0.8)
    };
    let rotary_width = (head_dim as f64 * fraction) as usize;
    ensure!(
        fraction.is_finite()
            && fraction > 0.
            && fraction <= 1.
            && rotary_width > 0
            && rotary_width.is_multiple_of(2),
        "Moonshine Streaming partial_rotary_factor={fraction} must select a positive even prefix of head_dim={head_dim}"
    );
    ensure!(
        (rotary_width / 2)
            .checked_mul(4)
            .is_some_and(|n| n <= options.graph_limits.max_inline_bytes),
        "Moonshine Streaming rotary width {rotary_width} exceeds the graph inline byte limit; use the original geometry or raise that limit"
    );
    let rotary = Rotary::new(
        rotary_width,
        base,
        1.,
        RotaryLayout::AdjacentPairs,
        None,
        1.,
    )?;
    let activation = match cfg.hidden_act.as_deref().unwrap_or("silu") {
        "silu" | "swish" => Activation::Silu,
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "Moonshine Streaming decoder hidden_act={other:?} is unsupported; use SiLU, GELU, or ReLU"
        ),
    };
    let inner = cfg.intermediate_size.map_or(1280, NonZeroUsize::get);
    let fused = inner
        .checked_mul(2)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Moonshine Streaming decoder fused MLP width must fit Int64")?;
    let depth = cfg.num_hidden_layers.map_or(6, NonZeroUsize::get);
    let vocab = cfg.vocab_size.map_or(32768, NonZeroUsize::get);
    ensure!(
        depth <= 512 && i64::try_from(vocab).is_ok(),
        "Moonshine Streaming decoder needs at most 512 layers and an Int64 vocabulary size"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = decoder_roles(&source)?;
    let memory = bind_memory(&mut roles, positions, encoder_width, hidden)?;
    let words = roles.take_parameter("embed_tokens.weight", &[vocab, hidden])?;
    let final_norm = norm(&mut roles, "norm", hidden)?;
    let bias = cfg.attention_bias.unwrap_or(false);
    let attention = |roles: &mut Roles<'_>, root: &str| -> Result<DecoderAttention> {
        Ok(DecoderAttention {
            query: linear(roles, &format!("{root}.q_proj"), q, hidden, bias)?,
            key: linear(roles, &format!("{root}.k_proj"), kv, hidden, bias)?,
            value: linear(roles, &format!("{root}.v_proj"), kv, hidden, bias)?,
            output: linear(roles, &format!("{root}.o_proj"), hidden, q, false)?,
        })
    };
    let layers = (0..depth)
        .map(|i| {
            let stem = format!("layers.{i}");
            Ok(RotaryCrossBlock {
                self_norm: norm(&mut roles, &format!("{stem}.input_layernorm"), hidden)?,
                self_attention: attention(&mut roles, &format!("{stem}.self_attn"))?,
                cross_norm: norm(
                    &mut roles,
                    &format!("{stem}.post_attention_layernorm"),
                    hidden,
                )?,
                cross_attention: attention(&mut roles, &format!("{stem}.encoder_attn"))?,
                mlp_norm: norm(&mut roles, &format!("{stem}.final_layernorm"), hidden)?,
                value_gate: ProjectionPair::concatenated(
                    linear(&mut roles, &format!("{stem}.mlp.fc1"), fused, hidden, true)?,
                    [inner, inner],
                )?,
                mlp_down: linear(&mut roles, &format!("{stem}.mlp.fc2"), hidden, inner, true)?,
                activation,
            })
        })
        .collect::<Result<_>>()?;
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected Moonshine Streaming decoder tensor {role:?}; restore the weights matching the original decoder configuration"
        );
    }
    let key = "proj_out.weight";
    let output = if source.tensors().any(|(name, _)| name == key) {
        let mut output = Roles::new(&source, key, Some(DataType::Float32))?;
        let stored = output.take_parameter(key, &[vocab, hidden])?;
        if cfg.tie_word_embeddings.unwrap_or(false) {
            let table = &words.binding().name;
            ensure!(
                source
                    .tensor_bytes(key)
                    .context("missing Moonshine output projection bytes")?
                    == source
                        .tensor_bytes(table)
                        .context("missing Moonshine word embedding bytes")?,
                "Moonshine Streaming tied projection differs from {table:?}; restore the original tensor alias"
            );
            words.clone()
        } else {
            stored
        }
    } else {
        ensure!(
            cfg.tie_word_embeddings.unwrap_or(false),
            "Moonshine Streaming untied decoder is missing proj_out.weight; restore the original output projection"
        );
        words.clone()
    };
    let decoder = RotaryCrossDecoder {
        words,
        memory,
        query_heads,
        kv_heads,
        rotary,
        layers,
        final_norm,
        logits: Linear::new(output, None, DataType::Float32)?,
    };
    Ok(BoundDecoder {
        decoder,
        source,
        positions,
        encoder_width,
        encoder_config,
    })
}

fn linear(
    roles: &mut Roles<'_>,
    stem: &str,
    out: usize,
    input: usize,
    bias: bool,
) -> Result<Linear> {
    let weight = roles.take_parameter(&format!("{stem}.weight"), &[out, input])?;
    let bias = bias
        .then(|| roles.take_parameter(&format!("{stem}.bias"), &[out]))
        .transpose()?;
    Ok(Linear::new(weight, bias, DataType::Float32)?)
}

fn norm(roles: &mut Roles<'_>, stem: &str, hidden: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        roles.take_parameter(&format!("{stem}.weight"), &[hidden])?,
        None,
        1e-5,
        DataType::Float32,
    )?)
}
