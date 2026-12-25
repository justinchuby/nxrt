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
    let width = audio.hidden_size.get();
    let inner = width
        .checked_mul(4)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 audio intermediate width exceeds Int64")?;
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
    // The source's feed-forward and block-final norms use Gemma4RMSNorm's
    // default epsilon, unlike convolution norms which take rms_norm_eps.
    let norm = |r: &mut Roles<'_>, role: &str| -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            r.take_parameter(role, &[width])?,
            1e-6,
            DataType::Float32,
        )?)
    };
    let pre_norm = norm(&mut roles, &format!("{stem}.pre_layer_norm.weight"))?;
    let post_norm = norm(&mut roles, &format!("{stem}.post_layer_norm.weight"))?;
    let output_norm = final_norm
        .then(|| norm(&mut roles, "norm_out.weight"))
        .transpose()?;
    let up = audio.projection(&mut roles, &format!("{stem}.ffw_layer_1"), inner, width)?;
    let down = audio.projection(&mut roles, &format!("{stem}.ffw_layer_2"), width, inner)?;
    ensure!(
        !roles
            .source
            .keys()
            .any(|key| key.starts_with(&format!("{stem}."))),
        "unexpected EmbeddingGemma 2 audio {stem} tensor in layer {layer}; restore the original bias and clipping layout"
    );
    let graph = AudioFeedForward {
        pre_norm,
        up,
        down,
        post_norm,
        activation: audio.activation()?,
        clip: audio.clip(dtype)?,
        residual_weight: audio.residual_weight.unwrap_or(0.5),
        dtype,
    }
    .build(output_norm.as_ref(), options.graph_limits)
    .context("build the EmbeddingGemma 2 audio feed-forward graph with standard ONNX opset 29")?;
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
    let width = audio.hidden_size.get();
    let twice = width
        .checked_mul(2)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 GLU width exceeds Int64")?;
    let activation = audio.activation()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let anchor = "linear_start.linear.weight";
    let stem = format!("audio_tower.layers.{layer}.lconv1d.");
    let namespaces = [format!("model.{stem}"), stem];
    let mut r = block_roles(&source, &namespaces, anchor, parent.declared_dtype()?)?;
    let dtype = r.dtype;
    let input_projection = audio.projection(&mut r, "linear_start", twice, width)?;
    let output_projection = audio.projection(&mut r, "linear_end", width, width)?;
    let pre_norm = audio.norm(&mut r, "pre_layer_norm.weight", width)?;
    let conv_norm = audio.norm(&mut r, "conv_norm.weight", width)?;
    let kernel = r.take_parameter(
        "depthwise_conv1d.weight",
        &[width, 1, audio.conv_kernel_size.get()],
    )?;
    ensure!(
        r.source.is_empty(),
        "unexpected EmbeddingGemma 2 audio convolution tensor in layer {layer}: {:?}",
        r.source.keys().next()
    );
    let conv_clip = audio.clip(dtype)?;
    let graph = CausalGluConv {
        pre_norm,
        input_projection,
        kernel,
        conv_norm,
        output_projection,
        activation,
        conv_clip,
        dtype,
    }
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
