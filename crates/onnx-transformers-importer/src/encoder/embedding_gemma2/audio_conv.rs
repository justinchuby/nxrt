use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::causal_glu_conv::{CausalGluConv, ClippedProjection},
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
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedEmbeddingGemma2AudioConv {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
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
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 audio convolution requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(&bytes)
        .context("read the original EmbeddingGemma 2 audio convolution config")?;
    let audio = parent.audio_config;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && audio.model_type == "gemma4_audio",
        "EmbeddingGemma 2 audio convolution requires the original Gemma 4 audio tower"
    );
    let depth = audio.num_hidden_layers.get();
    ensure!(
        layer < depth,
        "EmbeddingGemma 2 audio layer {layer} is outside 0..{depth}; select an original block"
    );
    let width = audio.hidden_size.get();
    let twice = width
        .checked_mul(2)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 GLU width exceeds Int64")?;
    let activation = match audio.hidden_act.as_deref().unwrap_or("silu") {
        "silu" => Activation::Silu,
        a => bail!("EmbeddingGemma 2 audio convolution needs original SiLU activation, got {a:?}"),
    };
    let declared = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?.or(
        declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let anchor = "linear_start.linear.weight";
    let stem = format!("audio_tower.layers.{layer}.lconv1d.");
    let wrapped = format!("model.{stem}");
    let mut found = [stem.as_str(), wrapped.as_str()].into_iter().filter(|p| {
        source
            .tensors()
            .any(|(key, _)| key == format!("{p}{anchor}"))
    });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!(
            "EmbeddingGemma 2 requires one original audio convolution namespace for layer {layer}"
        );
    };
    let mut r = Roles::in_namespace(&source, prefix, anchor, declared)?;
    let dtype = r.dtype;
    let mut projection = |stem, out| -> Result<ClippedProjection> {
        let linear = Linear::new(
            r.take_parameter(&format!("{stem}.linear.weight"), &[out, width])?,
            None,
            dtype,
        )?;
        let bounds = if audio.use_clipped_linears.unwrap_or(false) {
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
    };
    let input_projection = projection("linear_start", twice)?;
    let output_projection = projection("linear_end", width)?;
    let epsilon = audio.rms_norm_eps.unwrap_or(1e-6);
    let pre_norm = RmsNorm::new(
        r.take_parameter("pre_layer_norm.weight", &[width])?,
        epsilon,
        DataType::Float32,
    )?;
    let conv_norm = RmsNorm::new(
        r.take_parameter("conv_norm.weight", &[width])?,
        epsilon,
        DataType::Float32,
    )?;
    let kernel = r.take_parameter(
        "depthwise_conv1d.weight",
        &[width, 1, audio.conv_kernel_size.get()],
    )?;
    ensure!(
        r.source.is_empty(),
        "unexpected EmbeddingGemma 2 audio convolution tensor under {prefix}: {:?}",
        r.source.keys().next()
    );
    let configured = audio.gradient_clipping.unwrap_or(1e10);
    ensure!(
        configured.is_finite() && configured > 0.,
        "EmbeddingGemma 2 gradient_clipping must be finite and positive, got {configured}"
    );
    let conv_clip = if dtype == DataType::BFloat16 {
        configured.min(f32::from_bits(0x7f7f0000))
    } else {
        configured
    };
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
