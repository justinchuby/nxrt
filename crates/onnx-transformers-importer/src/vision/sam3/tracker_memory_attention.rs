use super::{
    geometry::{linear, norm},
    tracker_memory::{activation, memory_namespace, read_video_config},
};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    spatial_memory_attention::{SpatialMemoryAttention, SpatialMemoryAttentionLayer},
    spatial_prompt_encoder::PromptAttention,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    memory_attention_hidden_size: Option<NonZeroUsize>,
    memory_attention_num_layers: Option<NonZeroUsize>,
    memory_attention_num_attention_heads: Option<NonZeroUsize>,
    memory_attention_downsample_rate: Option<NonZeroUsize>,
    memory_attention_feed_forward_hidden_size: Option<NonZeroUsize>,
    memory_attention_feed_forward_hidden_act: Option<String>,
    memory_attention_rope_feat_sizes: Option<[usize; 2]>,
    memory_attention_rope_theta: Option<f32>,
    memory_encoder_output_channels: Option<NonZeroUsize>,
    rope_parameters: Option<Rotary>,
}

#[derive(Deserialize)]
struct Rotary {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

pub struct ImportedSam3TrackerMemoryAttention {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub grid: [usize; 2],
    pub width: usize,
    pub memory_width: usize,
}

/// Import attention over caller-selected frame memories. Supply at least one
/// frame of `[frames, pixels, batch, memory_width]` BFloat16 `memory_features`
/// and Float32 `memory_positions` (including temporal offsets). The Float32
/// vision inputs are `[pixels, batch, width]`. If `with_pointers` is set,
/// also supply Float32 `object_pointers` and `pointer_positions`, both
/// `[pointer_rows, batch, memory_width]`. Returns NCHW conditioned features.
pub fn import_sam3_tracker_memory_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    with_pointers: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMemoryAttention> {
    let config: Config = read_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let attention = config.bind(&source)?;
    bind_attention(&attention, &source, admission, with_pointers, options)
}

pub(super) fn import_attention_pair(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<[ImportedSam3TrackerMemoryAttention; 2]> {
    let config: Config = read_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let attention = config.bind(&source)?;
    Ok([
        bind_attention(&attention, &source, admission.clone(), true, options)?,
        bind_attention(&attention, &source, admission, false, options)?,
    ])
}

fn bind_attention(
    attention: &SpatialMemoryAttention,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    with_pointers: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMemoryAttention> {
    let graph = attention
        .build(with_pointers, options.graph_limits)
        .context("build SAM3 Tracker Video memory attention")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_memory_attention",
        ComponentArtifact::from_graph(graph),
        source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMemoryAttention {
        graph: artifact.into_parts().0,
        weights,
        grid: attention.grid,
        width: attention.width.get(),
        memory_width: attention.memory_width.get(),
    })
}

impl Config {
    fn bind(&self, source: &AdmittedSafeTensors) -> Result<SpatialMemoryAttention> {
        let width = self
            .memory_attention_hidden_size
            .unwrap_or(NonZeroUsize::new(256).unwrap());
        let heads = self
            .memory_attention_num_attention_heads
            .unwrap_or(NonZeroUsize::MIN);
        let rate = self
            .memory_attention_downsample_rate
            .map_or(1, NonZeroUsize::get);
        let inner = self
            .memory_attention_feed_forward_hidden_size
            .map_or(2048, NonZeroUsize::get);
        let input = width.get();
        let mid = input / rate;
        let head_size = NonZeroUsize::new(mid / heads)
            .filter(|head| head.get().is_multiple_of(4) && mid.is_multiple_of(heads.get()) && input.is_multiple_of(rate))
            .with_context(|| format!(
                "tracker memory attention hidden size {input}, downsample rate {rate}, and {heads} heads must resolve to a positive head width divisible by four"
            ))?;
        let memory_width = self
            .memory_encoder_output_channels
            .unwrap_or(NonZeroUsize::new(64).unwrap());
        let [w, h] = self.memory_attention_rope_feat_sizes.unwrap_or([72; 2]);
        let rope = self.rope_parameters.as_ref();
        ensure!(
            rope.and_then(|r| r.rope_type.as_deref())
                .is_none_or(|typ| typ == "axial"),
            "tracker video memory attention requires rope_parameters.rope_type=axial"
        );
        let theta = rope
            .and_then(|r| r.rope_theta)
            .or(self.memory_attention_rope_theta)
            .unwrap_or(10_000.);
        let nonlinearity = activation(
            Some(
                self.memory_attention_feed_forward_hidden_act
                    .as_deref()
                    .unwrap_or("relu"),
            ),
            "memory_attention_feed_forward_hidden_act",
        )?;
        let namespace = memory_namespace(source, "memory_attention")?;
        let mut roles = Roles::in_namespace(
            source,
            &namespace,
            "layer_norm.weight",
            Some(DataType::Float32),
        )?;
        let mut layers = Vec::new();
        for i in 0..self
            .memory_attention_num_layers
            .map_or(4, NonZeroUsize::get)
        {
            let stem = format!("layers.{i}");
            layers.push(SpatialMemoryAttentionLayer {
                self_attention: attention(
                    &mut roles,
                    &format!("{stem}.self_attn"),
                    input,
                    input,
                    mid,
                )?,
                cross_attention: attention(
                    &mut roles,
                    &format!("{stem}.cross_attn_image"),
                    input,
                    memory_width.get(),
                    mid,
                )?,
                norms: [
                    norm(&mut roles, &format!("{stem}.layer_norm1"), input)?,
                    norm(&mut roles, &format!("{stem}.layer_norm2"), input)?,
                    norm(&mut roles, &format!("{stem}.layer_norm3"), input)?,
                ],
                expansion: linear(&mut roles, &format!("{stem}.linear1"), inner, input)?,
                contraction: linear(&mut roles, &format!("{stem}.linear2"), input, inner)?,
                activation: nonlinearity,
            });
        }
        let output_norm = norm(&mut roles, "layer_norm", input)?;
        if let Some(key) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected tracker memory attention tensor {namespace}{key}; restore the matching checkpoint configuration and original weights"
            );
        }
        Ok(SpatialMemoryAttention {
            grid: [h, w],
            width,
            memory_width,
            heads,
            head_size,
            theta,
            layers,
            output_norm,
        })
    }
}

fn attention(
    roles: &mut Roles<'_>,
    stem: &str,
    query: usize,
    kv: usize,
    inner: usize,
) -> Result<PromptAttention> {
    let mut projection =
        |name, out, input| linear(roles, &format!("{stem}.{name}_proj"), out, input);
    Ok(PromptAttention {
        query: projection("q", inner, query)?,
        key: projection("k", inner, kv)?,
        value: projection("v", inner, kv)?,
        output: projection("o", query, inner)?,
    })
}
