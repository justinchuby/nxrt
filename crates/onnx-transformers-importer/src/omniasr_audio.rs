//! Source binding for the OmniASR CTC parent's original waveform tower.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver, vision::layer_norm,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::AttentionWeights,
        patch_token_encoder::{Attention, Block},
        waveform_position_encoder::{FeatureStage, TemporalConv, WaveformPositionEncoder},
    },
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("omniasr_ctc").with_explicit_component("import_omniasr_ctc_checkpoint");
pub(crate) const AUDIO_REGISTRATION: FamilyRegistration = FamilyRegistration::new("omniasr_audio")
    .with_explicit_component("import_omniasr_audio_checkpoint");

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    audio_config: Audio,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    vocab_size: Option<NonZeroUsize>,
    #[serde(default)]
    blank_token_id: usize,
}

#[derive(Deserialize)]
struct Audio {
    architectures: Option<Vec<String>>,
    model_type: String,
    hidden_size: NonZeroUsize,
    conv_dim: Vec<NonZeroUsize>,
    conv_kernel: Vec<NonZeroUsize>,
    conv_stride: Vec<NonZeroUsize>,
    conv_bias: bool,
    num_attention_heads: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_conv_pos_embeddings: NonZeroUsize,
    num_conv_pos_embedding_groups: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    layer_norm_eps: f32,
    hidden_act: String,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedOmniAsrAudio {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// Minimum number of valid samples per batch item.
    pub minimum_samples: usize,
}

pub struct ImportedOmniAsrCtc {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub minimum_samples: usize,
    pub vocab_size: NonZeroUsize,
    pub blank_token_id: usize,
}

struct Prepared {
    model: WaveformPositionEncoder,
    source: AdmittedSafeTensors,
    minimum_samples: usize,
    vocab_size: Option<NonZeroUsize>,
    blank_token_id: usize,
}

#[derive(PartialEq)]
enum Target {
    Audio,
    Ctc,
}

/// Import waveform-to-hidden states from the standalone tower or CTC parent.
/// Feed normalized
/// Float32 `input_values` `[batch, 1, samples]` and, for the masked graph,
/// a right-padded binary Int64 `padding_mask` `[batch, samples]`.
pub fn import_omniasr_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    masked: bool,
) -> Result<ImportedOmniAsrAudio> {
    let prepared = prepare(directory, admission.clone(), options, Target::Audio)?;
    let graph = prepared
        .model
        .build(masked, options.graph_limits)
        .context("build the OmniASR waveform audio tower")?;
    let (graph, weights) = bind_graph("omniasr_audio", graph, &prepared.source, admission)?;
    Ok(ImportedOmniAsrAudio {
        graph,
        weights,
        minimum_samples: prepared.minimum_samples,
    })
}

/// Import waveform-to-CTC logits, with an optional right-padding mask.
/// The mask port and minimum input length are the same as for the audio tower.
pub fn import_omniasr_ctc_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    masked: bool,
) -> Result<ImportedOmniAsrCtc> {
    let prepared = prepare(directory, admission.clone(), options, Target::Ctc)?;
    let vocab_size = prepared
        .vocab_size
        .context("OmniASR CTC requires the original nonzero vocab_size")?;
    let blank_token_id = prepared.blank_token_id;
    ensure!(
        blank_token_id < vocab_size.get(),
        "OmniASR blank_token_id {blank_token_id} is outside vocabulary {vocab_size}; restore the original tokenizer config"
    );
    let mut roles = Roles::in_namespace(
        &prepared.source,
        "ctc_head.",
        "weight",
        Some(DataType::Float32),
    )?;
    let head = Linear::new(
        roles.take_parameter("weight", &[vocab_size.get(), prepared.model.hidden.get()])?,
        Some(roles.take_parameter("bias", &[vocab_size.get()])?),
        DataType::Float32,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected OmniASR CTC head tensor {:?}; restore the original affine projection",
        roles.source.keys().next()
    );
    let graph = prepared
        .model
        .build_ctc(&head, masked, options.graph_limits)
        .context("build the OmniASR waveform-to-CTC graph")?;
    let (graph, weights) = bind_graph("omniasr_ctc", graph, &prepared.source, admission)?;
    Ok(ImportedOmniAsrCtc {
        graph,
        weights,
        minimum_samples: prepared.minimum_samples,
        vocab_size,
        blank_token_id,
    })
}

fn bind_graph(
    name: &str,
    graph: Graph,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(Graph, Arc<WeightStore>)> {
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

fn prepare(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    target: Target,
) -> Result<Prepared> {
    ensure!(
        options.context_limit.is_none(),
        "OmniASR audio does not use a language context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let (c, parent_dtype, vocab_size, blank_token_id, prefix) = match identity.model_type.as_str() {
        "omniasr_ctc" => {
            let parent: Parent = serde_json::from_slice(&bytes)
                .context("read original OmniASR CTC parent config")?;
            ensure!(
                parent
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["OmniASRForCTC"])
                    && parent.audio_config.model_type == "omniasr_audio",
                "OmniASR CTC parent must declare OmniASRForCTC and nested omniasr_audio; restore the original config"
            );
            let dtype = declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?;
            (
                parent.audio_config,
                dtype,
                parent.vocab_size,
                parent.blank_token_id,
                "model.audio_tower.",
            )
        }
        "omniasr_audio" if target == Target::Audio => {
            let c: Audio = serde_json::from_slice(&bytes)
                .context("read original standalone OmniASR audio config")?;
            ensure!(
                c.architectures
                    .as_deref()
                    .is_none_or(|a| a == ["OmniASRAudioModel"]),
                "standalone OmniASR audio must declare OmniASRAudioModel; restore the original config"
            );
            (c, None, None, 0, "")
        }
        other if target == Target::Ctc => anyhow::bail!(
            "OmniASR CTC import requires the omniasr_ctc parent, got {other:?}; supply the checkpoint with the CTC head"
        ),
        other => anyhow::bail!(
            "OmniASR audio import cannot read model_type {other:?}; supply the original omniasr_audio or omniasr_ctc config"
        ),
    };
    let stages = c.conv_dim.len();
    let depth = c.num_hidden_layers.get();
    let hidden = c.hidden_size.get();
    let groups = c.num_conv_pos_embedding_groups.get();
    let kernel = c.num_conv_pos_embeddings.get();
    ensure!(
        stages > 0
            && c.conv_kernel.len() == stages
            && c.conv_stride.len() == stages
            && stages <= options.graph_limits.max_nodes
            && depth <= options.graph_limits.max_nodes
            && hidden.is_multiple_of(c.num_attention_heads.get())
            && hidden.is_multiple_of(groups)
            && kernel.is_multiple_of(2)
            && c.layer_norm_eps.is_finite()
            && c.layer_norm_eps > 0.,
        "OmniASR audio requires equal nonempty convolution schedules and depth within the graph budget, heads and groups dividing the hidden width, an even positional kernel, and positive finite epsilon"
    );
    let minimum_samples = c.conv_kernel.iter().zip(&c.conv_stride).rev().try_fold(
        1usize, |n, (kernel, stride)| (n - 1).checked_mul(stride.get())?.checked_add(kernel.get()),
    ).filter(|&n| i64::try_from(n).is_ok())
        .context("OmniASR waveform receptive field exceeds Int64; restore the original subsampling geometry")?;
    let activation = match c.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        other => anyhow::bail!(
            "unsupported OmniASR audio activation {other:?}; use the original GELU config"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(parent_dtype);
    ensure!(
        dtype == Some(DataType::Float32),
        "OmniASR audio requires the released Float32 profile; restore its original declared dtype and weights"
    );
    let source = open_checkpoint_weights(directory, admission)?;
    let mut roles = Roles::in_namespace(
        &source,
        prefix,
        "subsampling.conv_layers.0.conv.weight",
        dtype,
    )?;
    let mut input = 1;
    let mut frontend = Vec::with_capacity(stages);
    for (i, ((width, kernel), stride)) in c
        .conv_dim
        .iter()
        .zip(&c.conv_kernel)
        .zip(&c.conv_stride)
        .enumerate()
    {
        let p = format!("subsampling.conv_layers.{i}");
        let width = width.get();
        frontend.push(FeatureStage {
            convolution: TemporalConv {
                weight: roles.take(&format!("{p}.conv.weight"), &[width, input, kernel.get()])?,
                bias: c
                    .conv_bias
                    .then(|| roles.take(&format!("{p}.conv.bias"), &[width]))
                    .transpose()?,
                kernel: *kernel,
                stride: *stride,
                groups: NonZeroUsize::MIN,
            },
            norm: layer_norm(&mut roles, &format!("{p}.layer_norm"), width)?,
        });
        input = width;
    }
    let projection_norm = layer_norm(&mut roles, "subsampling.layer_norm", input)?;
    let projection = roles.linear("subsampling.projection", hidden, input, true)?;
    let position = TemporalConv {
        weight: roles.take(
            "encode_positions.conv.weight",
            &[hidden, hidden / groups, kernel],
        )?,
        bias: Some(roles.take("encode_positions.conv.bias", &[hidden])?),
        kernel: c.num_conv_pos_embeddings,
        stride: NonZeroUsize::MIN,
        groups: c.num_conv_pos_embedding_groups,
    };
    let mut blocks = Vec::with_capacity(depth);
    let intermediate = c.intermediate_size.get();
    for i in 0..depth {
        let key = |p: &str| format!("layers.{i}.{p}");
        blocks.push(Block {
            attention_norm: layer_norm(&mut roles, &key("layer_norm"), hidden)?,
            attention: Attention {
                qkv: AttentionWeights::Separate {
                    query: roles.linear(&key("attention.q_proj"), hidden, hidden, true)?,
                    key: roles.linear(&key("attention.k_proj"), hidden, hidden, true)?,
                    value: roles.linear(&key("attention.v_proj"), hidden, hidden, true)?,
                },
                output: roles.linear(&key("attention.out_proj"), hidden, hidden, true)?,
            },
            mlp_norm: layer_norm(&mut roles, &key("final_layer_norm"), hidden)?,
            up: roles.linear(
                &key("feed_forward.intermediate_dense"),
                intermediate,
                hidden,
                true,
            )?,
            down: roles.linear(
                &key("feed_forward.output_dense"),
                hidden,
                intermediate,
                true,
            )?,
            activation,
        });
    }
    let final_norm = layer_norm(&mut roles, "layer_norm", hidden)?;
    ensure!(
        roles.source.is_empty(),
        "unexpected OmniASR audio tensor {:?}; restore the original model.audio_tower namespace",
        roles.source.keys().next()
    );
    let model = WaveformPositionEncoder {
        stages: frontend,
        projection_norm,
        projection,
        position,
        blocks,
        final_norm,
        activation,
        epsilon: c.layer_norm_eps,
        heads: c.num_attention_heads,
        hidden: c.hidden_size,
        tensors: roles.bindings,
    };
    Ok(Prepared {
        model,
        source,
        minimum_samples,
        vocab_size,
        blank_token_id,
    })
}
