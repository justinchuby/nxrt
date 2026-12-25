use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        audio_feed_forward::AudioFeedForward,
        causal_glu_conv::{CausalGluConv, ClippedProjection},
        chunked_audio_attention::ChunkedAudioAttention,
        chunked_audio_encoder::{self, ChunkedAudioBlock},
    },
    nn::{Activation, Linear, RmsNorm},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    audio_config: Audio,
}

#[derive(Deserialize)]
struct Audio {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    conv_kernel_size: NonZeroUsize,
    hidden_act: Option<String>,
    gradient_clipping: Option<f32>,
    rms_norm_eps: Option<f32>,
    use_clipped_linears: Option<bool>,
    residual_weight: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_attention_heads: Option<NonZeroUsize>,
    attention_chunk_size: Option<NonZeroUsize>,
    attention_context_left: Option<NonZeroUsize>,
    attention_context_right: Option<usize>,
    attention_logit_cap: Option<f32>,
    attention_invalid_logits_value: Option<f32>,
}

pub struct ImportedEmbeddingGemma2AudioConv {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

impl Parent {
    fn read(directory: &Path, layer: usize) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        ensure!(
            resolver::checkpoint_identity(&bytes)?.model_type == PARENT_TYPE,
            "EmbeddingGemma 2 audio block import requires the original parent config"
        );
        let parent: Self = serde_json::from_slice(&bytes)
            .context("read the original EmbeddingGemma 2 audio block config")?;
        ensure!(
            parent
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["EmbeddingGemma2Model"])
                && parent.audio_config.model_type == "gemma4_audio",
            "EmbeddingGemma 2 audio block import requires the original Gemma 4 audio tower"
        );
        let depth = parent.audio_config.num_hidden_layers.get();
        ensure!(
            layer < depth,
            "EmbeddingGemma 2 audio layer {layer} is outside 0..{depth}; select an original block"
        );
        Ok(parent)
    }

    fn declared_dtype(&self) -> Result<Option<DataType>> {
        Ok(declared_dtype(
            self.audio_config.dtype.as_deref(),
            self.audio_config.torch_dtype.as_deref(),
        )?
        .or(declared_dtype(
            self.dtype.as_deref(),
            self.torch_dtype.as_deref(),
        )?))
    }
}

impl Audio {
    fn activation(&self) -> Result<Activation> {
        match self.hidden_act.as_deref().unwrap_or("silu") {
            "silu" => Ok(Activation::Silu),
            a => bail!("EmbeddingGemma 2 audio block needs original SiLU activation, got {a:?}"),
        }
    }

    fn clip(&self, dtype: DataType) -> Result<f32> {
        let configured = self.gradient_clipping.unwrap_or(1e10);
        ensure!(
            configured.is_finite() && configured > 0.,
            "EmbeddingGemma 2 gradient_clipping must be finite and positive, got {configured}"
        );
        Ok(if dtype == DataType::BFloat16 {
            configured.min(f32::from_bits(0x7f7f0000))
        } else {
            configured
        })
    }

    fn norm(&self, roles: &mut Roles<'_>, role: &str, width: usize) -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            roles.take_parameter(role, &[width])?,
            self.rms_norm_eps.unwrap_or(1e-6),
            DataType::Float32,
        )?)
    }

    fn projection(
        &self,
        r: &mut Roles<'_>,
        stem: &str,
        out: usize,
        input: usize,
    ) -> Result<ClippedProjection> {
        let linear = Linear::new(
            r.take_parameter(&format!("{stem}.linear.weight"), &[out, input])?,
            None,
            r.dtype,
        )?;
        let bounds = if self.use_clipped_linears.unwrap_or(false) {
            Some([
                r.take_parameter(&format!("{stem}.input_min"), &[])?,
                r.take_parameter(&format!("{stem}.input_max"), &[])?,
                r.take_parameter(&format!("{stem}.output_min"), &[])?,
                r.take_parameter(&format!("{stem}.output_max"), &[])?,
            ])
        } else {
            None
        };
        Ok(ClippedProjection { linear, bounds })
    }
}

fn block_roles<'a>(
    source: &'a AdmittedSafeTensors,
    namespaces: &'a [String; 2],
    anchor: &str,
    declared: Option<DataType>,
) -> Result<Roles<'a>> {
    let mut found = namespaces.iter().filter(|p| {
        source
            .tensors()
            .any(|(key, _)| key == format!("{p}{anchor}"))
    });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!(
            "EmbeddingGemma 2 requires one original audio namespace among {namespaces:?} containing {anchor}"
        );
    };
    Roles::in_namespace(source, prefix, anchor, declared)
}

pub struct ImportedEmbeddingGemma2AudioAttention {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import one audio block's chunk-relative attention and residual.
/// Pass `audio_hidden_states` from its pre-attention feed-forward stage and
/// the subsampler's reduced Bool `audio_attention_mask`.
pub fn import_embedding_gemma2_audio_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedEmbeddingGemma2AudioAttention> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio attention does not take a text context_limit"
    );
    let parent = Parent::read(directory, layer)?;
    let audio = &parent.audio_config;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let path = format!("audio_tower.layers.{layer}.");
    let namespaces = [format!("model.{path}"), path];
    let mut roles = block_roles(
        &source,
        &namespaces,
        "self_attn.q_proj.linear.weight",
        parent.declared_dtype()?,
    )?;
    let dtype = roles.dtype;
    let attention = bind_attention(audio, &mut roles)?;
    let graph = attention.build(options.graph_limits)
        .context("build the EmbeddingGemma 2 chunk-relative audio attention graph with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_attention",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioAttention {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

fn default_norm(roles: &mut Roles<'_>, role: &str, width: usize) -> Result<RmsNorm> {
    Ok(RmsNorm::new(
        roles.take_parameter(role, &[width])?,
        1e-6,
        DataType::Float32,
    )?)
}

fn bind_attention(audio: &Audio, roles: &mut Roles<'_>) -> Result<ChunkedAudioAttention> {
    let width = audio.hidden_size.get();
    let heads = audio
        .num_attention_heads
        .context("EmbeddingGemma 2 audio attention needs num_attention_heads")?;
    ensure!(
        width.is_multiple_of(heads.get()) && width.is_multiple_of(2),
        "EmbeddingGemma 2 audio hidden width {width} must be even and divisible by {heads} heads"
    );
    let dtype = roles.dtype;
    let attention = ChunkedAudioAttention {
        heads,
        chunk: audio
            .attention_chunk_size
            .context("EmbeddingGemma 2 audio attention needs attention_chunk_size")?,
        left: audio
            .attention_context_left
            .context("EmbeddingGemma 2 audio attention needs attention_context_left")?,
        right: audio.attention_context_right.unwrap_or(0),
        cap: audio.attention_logit_cap.unwrap_or(50.),
        invalid_logit: audio.attention_invalid_logits_value.unwrap_or(-1e9),
        clip: audio.clip(dtype)?,
        dtype,
        pre_norm: default_norm(roles, "norm_pre_attn.weight", width)?,
        post_norm: default_norm(roles, "norm_post_attn.weight", width)?,
        query: audio.projection(roles, "self_attn.q_proj", width, width)?,
        key: audio.projection(roles, "self_attn.k_proj", width, width)?,
        value: audio.projection(roles, "self_attn.v_proj", width, width)?,
        output: audio.projection(roles, "self_attn.post", width, width)?,
        relative_key: Linear::new(
            roles.take_parameter("self_attn.relative_k_proj.weight", &[width, width])?,
            None,
            dtype,
        )?,
        dim_scale: roles.take_parameter("self_attn.per_dim_scale", &[width / heads.get()])?,
    };
    ensure!(
        !roles.source.keys().any(|key| key.starts_with("self_attn.")),
        "unexpected EmbeddingGemma 2 audio tensor under {}self_attn.; restore the original source layout",
        roles.namespace
    );
    Ok(attention)
}

#[derive(Clone, Copy, Debug)]
pub enum EmbeddingGemma2AudioFeedForward {
    BeforeAttention,
    AfterConvolution,
}

pub struct ImportedEmbeddingGemma2AudioFeedForward {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import one of the two weighted feed-forward residuals in a Gemma 4 audio block.
/// The post-convolution route also applies the block's final clip and RMS norm.
pub fn import_embedding_gemma2_audio_feed_forward_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
    stage: EmbeddingGemma2AudioFeedForward,
) -> Result<ImportedEmbeddingGemma2AudioFeedForward> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio feed-forward does not take a text context_limit"
    );
    let parent = Parent::read(directory, layer)?;
    let audio = &parent.audio_config;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (stem, final_norm) = match stage {
        EmbeddingGemma2AudioFeedForward::BeforeAttention => ("feed_forward1", false),
        EmbeddingGemma2AudioFeedForward::AfterConvolution => ("feed_forward2", true),
    };
    let path = format!("audio_tower.layers.{layer}.");
    let namespaces = [format!("model.{path}"), path];
    let anchor = format!("{stem}.ffw_layer_1.linear.weight");
    let mut roles = block_roles(&source, &namespaces, &anchor, parent.declared_dtype()?)?;
    let dtype = roles.dtype;
    let ff = bind_feed_forward(audio, &mut roles, stem)?;
    let output_norm = final_norm
        .then(|| default_norm(&mut roles, "norm_out.weight", audio.hidden_size.get()))
        .transpose()?;
    let graph = ff
        .build(output_norm.as_ref(), options.graph_limits)
        .context(
            "build the EmbeddingGemma 2 audio feed-forward graph with standard ONNX opset 29",
        )?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_feed_forward",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioFeedForward {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

fn bind_feed_forward(audio: &Audio, roles: &mut Roles<'_>, stem: &str) -> Result<AudioFeedForward> {
    let width = audio.hidden_size.get();
    let inner = width
        .checked_mul(4)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 audio intermediate width exceeds Int64")?;
    let dtype = roles.dtype;
    // The source's feed-forward and block-final norms use Gemma4RMSNorm's
    // default epsilon, unlike convolution norms which take rms_norm_eps.
    let pre_norm = default_norm(roles, &format!("{stem}.pre_layer_norm.weight"), width)?;
    let post_norm = default_norm(roles, &format!("{stem}.post_layer_norm.weight"), width)?;
    let up = audio.projection(roles, &format!("{stem}.ffw_layer_1"), inner, width)?;
    let down = audio.projection(roles, &format!("{stem}.ffw_layer_2"), width, inner)?;
    ensure!(
        !roles
            .source
            .keys()
            .any(|key| key.starts_with(&format!("{stem}."))),
        "unexpected EmbeddingGemma 2 audio {stem} tensor under {}; restore the original bias and clipping layout",
        roles.namespace
    );
    Ok(AudioFeedForward {
        pre_norm,
        up,
        down,
        post_norm,
        activation: audio.activation()?,
        clip: audio.clip(dtype)?,
        residual_weight: audio.residual_weight.unwrap_or(0.5),
        dtype,
    })
}

/// Import one layer's offline causal GLU convolution, including its residual.
/// Feed checkpoint-precision `audio_hidden_states` after the layer's attention.
pub fn import_embedding_gemma2_audio_conv_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedEmbeddingGemma2AudioConv> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio convolution does not take a text context_limit"
    );
    let parent = Parent::read(directory, layer)?;
    let audio = &parent.audio_config;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let anchor = "linear_start.linear.weight";
    let stem = format!("audio_tower.layers.{layer}.lconv1d.");
    let namespaces = [format!("model.{stem}"), stem];
    let mut r = block_roles(&source, &namespaces, anchor, parent.declared_dtype()?)?;
    let dtype = r.dtype;
    let conv = bind_convolution(audio, &mut r, "")?;
    ensure!(
        r.source.is_empty(),
        "unexpected EmbeddingGemma 2 audio convolution tensor in layer {layer}: {:?}",
        r.source.keys().next()
    );
    let graph = conv
        .build(options.graph_limits)
        .context("build the EmbeddingGemma 2 causal GLU convolution with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_conv",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioConv {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

fn bind_convolution(audio: &Audio, r: &mut Roles<'_>, prefix: &str) -> Result<CausalGluConv> {
    let width = audio.hidden_size.get();
    let twice = width
        .checked_mul(2)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 GLU width exceeds Int64")?;
    let dtype = r.dtype;
    Ok(CausalGluConv {
        pre_norm: audio.norm(r, &format!("{prefix}pre_layer_norm.weight"), width)?,
        input_projection: audio.projection(r, &format!("{prefix}linear_start"), twice, width)?,
        kernel: r.take_parameter(
            &format!("{prefix}depthwise_conv1d.weight"),
            &[width, 1, audio.conv_kernel_size.get()],
        )?,
        conv_norm: audio.norm(r, &format!("{prefix}conv_norm.weight"), width)?,
        output_projection: audio.projection(r, &format!("{prefix}linear_end"), width, width)?,
        activation: audio.activation()?,
        conv_clip: audio.clip(dtype)?,
        dtype,
    })
}

/// Import all the released audio transformer blocks, before the audio readout.
/// Feed the subsampler's `audio_embeddings` and reduced Bool `audio_attention_mask`.
pub fn import_embedding_gemma2_audio_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2AudioEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio encoder does not take a text context_limit"
    );
    let parent = Parent::read(directory, 0)?;
    let audio = &parent.audio_config;
    let declared = parent.declared_dtype()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let count = audio.num_hidden_layers.get();
    ensure!(
        count <= 512,
        "EmbeddingGemma 2 audio encoder depth {count} exceeds 512"
    );
    let anchor = "self_attn.q_proj.linear.weight";
    let roots = ["audio_tower.layers.", "model.audio_tower.layers."];
    let mut found = roots.into_iter().filter(|root| {
        source
            .tensors()
            .any(|(key, _)| key == format!("{root}0.{anchor}"))
    });
    let (Some(root), None) = (found.next(), found.next()) else {
        bail!("EmbeddingGemma 2 needs a single original audio encoder namespace");
    };
    let mut blocks = Vec::with_capacity(count);
    let mut dtype = declared;
    for (key, _) in source.tensors() {
        if let Some(role) = key.strip_prefix(root) {
            let valid = role.split_once('.').is_some_and(|(i, _)| {
                i.parse::<usize>()
                    .is_ok_and(|n| n < count && n.to_string() == i)
            });
            ensure!(
                valid,
                "EmbeddingGemma 2 tensor {key:?} is outside the configured {count} audio blocks"
            );
        }
    }
    for i in 0..count {
        let prefix = format!("{root}{i}.");
        let mut roles = Roles::in_namespace(&source, &prefix, anchor, dtype)
            .with_context(|| format!("bind EmbeddingGemma 2 audio block {i}"))?;
        dtype = Some(roles.dtype);
        blocks.push(ChunkedAudioBlock {
            before_attention: bind_feed_forward(audio, &mut roles, "feed_forward1")?,
            attention: bind_attention(audio, &mut roles)?,
            convolution: bind_convolution(audio, &mut roles, "lconv1d.")?,
            after_convolution: bind_feed_forward(audio, &mut roles, "feed_forward2")?,
            output_norm: default_norm(&mut roles, "norm_out.weight", audio.hidden_size.get())?,
        });
        ensure!(
            roles.source.is_empty(),
            "unexpected EmbeddingGemma 2 audio block {i} tensor: {:?}",
            roles.source.keys().next()
        );
    }
    let dtype = dtype.context("EmbeddingGemma 2 audio encoder has no source block dtype")?;
    let graph =
        chunked_audio_encoder::build(&blocks, audio.hidden_size, dtype, options.graph_limits)
            .context("build the EmbeddingGemma 2 audio transformer with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioEncoder {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

pub struct ImportedEmbeddingGemma2AudioEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}
