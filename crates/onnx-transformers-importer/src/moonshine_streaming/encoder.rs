use super::{Encoder, Framing, read_encoder_config};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::windowed_waveform_encoder::{WindowedWaveformBlock, WindowedWaveformEncoder},
    nn::{Activation, Linear, Mlp},
};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub struct ImportedMoonshineStreamingEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sample_rate: usize,
    pub frame_samples: usize,
}

/// Import Moonshine Streaming's offline waveform-to-acoustic encoder.
/// Feed the same padded waveform and binary mask as the frontend.
pub fn import_moonshine_streaming_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingEncoder> {
    let config = read_encoder_config(directory, options)?;
    let framing = config.framing()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_encoder(&config, &framing, &source)?
        .build(options.graph_limits)
        .context("build the Moonshine Streaming windowed acoustic encoder")?;
    let (artifact, weights) = bind_component(
        "moonshine_streaming_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingEncoder {
        graph: artifact.into_parts().0,
        weights,
        sample_rate: framing.sample_rate,
        frame_samples: framing.frame_samples,
    })
}

pub(super) fn bind_encoder(
    config: &Encoder,
    framing: &Framing,
    source: &AdmittedSafeTensors,
) -> Result<WindowedWaveformEncoder> {
    let hidden = framing.hidden;
    let depth = config.num_hidden_layers.unwrap_or(6);
    let defaults = [[16, 4], [16, 4], [16, 0], [16, 0], [16, 4], [16, 4]];
    let windows = config.sliding_windows.as_deref().unwrap_or(&defaults);
    ensure!(
        (1..=512).contains(&depth)
            && windows.len() == depth
            && windows.iter().all(|&[left, right]| left > 0 && right >= 0),
        "Moonshine Streaming needs one valid [positive left, nonnegative right] window per encoder layer (num_hidden_layers={depth})"
    );
    let query_heads = config
        .num_attention_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    let kv_heads = config
        .num_key_value_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    ensure!(
        query_heads.get().is_multiple_of(kv_heads.get()),
        "Moonshine Streaming num_attention_heads={query_heads} must be a multiple of num_key_value_heads={kv_heads}"
    );
    let head_dim = config.head_dim.unwrap_or(hidden / query_heads.get());
    let width = |count: NonZeroUsize| {
        count.get().checked_mul(head_dim)
        .filter(|&w| w > 0 && i64::try_from(w).is_ok())
        .with_context(|| format!("Moonshine Streaming head_dim={head_dim} and {count} heads must yield a positive Int64 projection width"))
    };
    let q = width(query_heads)?;
    let kv = width(kv_heads)?;
    let inner = config.intermediate_size.unwrap_or(1280);
    ensure!(
        inner > 0 && i64::try_from(inner).is_ok(),
        "Moonshine Streaming intermediate_size={inner} must be a positive Int64 width"
    );
    let activation = match config.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        name => anyhow::bail!(
            "Moonshine Streaming encoder hidden_act={name:?} is unsupported; use a GELU, ReLU, or SiLU checkpoint"
        ),
    };
    let (frontend, namespace) = framing.bind_frontend(source)?;
    let dtype = DataType::Float32;
    let mut roles = Roles::in_namespace(source, namespace, "final_norm.gamma", Some(dtype))?;
    let mut linear = |name: &str, out, input, bias: bool| -> Result<Linear> {
        let weight = roles.take_parameter(&format!("{name}.weight"), &[out, input])?;
        let bias_key = format!("{name}.bias");
        ensure!(
            bias || !roles.source.contains_key(bias_key.as_str()),
            "Moonshine Streaming attention_bias=false conflicts with {name}.bias; restore the original config"
        );
        let bias = bias
            .then(|| roles.take_parameter(&bias_key, &[out]))
            .transpose()?;
        Ok(Linear::new(weight, bias, dtype)?)
    };
    let bias = config.attention_bias.unwrap_or(false);
    let projections = (0..depth)
        .map(|i| {
            let base = format!("layers.{i}");
            Ok((
                linear(&format!("{base}.self_attn.q_proj"), q, hidden, bias)?,
                linear(&format!("{base}.self_attn.k_proj"), kv, hidden, bias)?,
                linear(&format!("{base}.self_attn.v_proj"), kv, hidden, bias)?,
                linear(&format!("{base}.self_attn.o_proj"), hidden, q, bias)?,
                Mlp::new(
                    linear(&format!("{base}.mlp.fc1"), inner, hidden, true)?,
                    linear(&format!("{base}.mlp.fc2"), hidden, inner, true)?,
                    activation,
                )?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let blocks = projections
        .into_iter()
        .zip(windows)
        .enumerate()
        .map(|(i, ((query, key, value, output, mlp), &window))| {
            Ok(WindowedWaveformBlock {
                query,
                key,
                value,
                output,
                mlp,
                window,
                attention_scale: roles
                    .take_parameter(&format!("layers.{i}.input_layernorm.gamma"), &[hidden])?,
                mlp_scale: roles.take_parameter(
                    &format!("layers.{i}.post_attention_layernorm.gamma"),
                    &[hidden],
                )?,
            })
        })
        .collect::<Result<_>>()?;
    let final_scale = roles.take_parameter("final_norm.gamma", &[hidden])?;
    if let Some(role) = roles
        .source
        .keys()
        .find(|k| k.starts_with("layers.") || k.starts_with("final_norm."))
    {
        anyhow::bail!(
            "unexpected Moonshine Streaming encoder tensor {role:?}; restore the weights matching the layer configuration"
        );
    }
    Ok(WindowedWaveformEncoder {
        frontend,
        query_heads,
        kv_heads,
        blocks,
        final_scale,
    })
}
