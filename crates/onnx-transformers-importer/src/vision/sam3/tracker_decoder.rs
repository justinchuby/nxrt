use super::geometry::{linear, norm};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    spatial_prompt_encoder::PromptAttention,
    two_way_spatial_attention::{SpatialFeedForward, TwoWaySpatialAttention, TwoWaySpatialLayer},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    mask_decoder_config: Option<Decoder>,
}

#[derive(Default, Deserialize)]
struct Decoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<NonZeroUsize>,
    mlp_dim: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    attention_downsample_rate: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3TrackerTwoWay {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

/// Import the unconditioned two-way transformer of the SAM3 tracker mask
/// decoder. Feed prepared `[prompt_batch, tokens, width]` point embeddings
/// (including output tokens) and raster `[prompt_batch, pixels, width]`
/// image embeddings (including dense prompts) and positions. Repeat image
/// rows per prompt set before calling. This does not decode or select masks.
pub fn import_sam3_tracker_two_way_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerTwoWay> {
    let bytes = vision_config(directory, options)?;
    let config = read_config(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = config.bind(&source)?;
    let graph = component
        .build(options.graph_limits)
        .context("build the SAM3 tracker two-way transformer")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_two_way",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerTwoWay {
        graph: artifact.into_parts().0,
        weights,
        width: component.width.get(),
    })
}

fn read_config(bytes: &[u8]) -> Result<Decoder> {
    ensure!(
        checkpoint_identity(bytes)?.model_type == "sam3_tracker",
        "SAM3 tracker two-way attention requires a built-in Sam3TrackerModel checkpoint"
    );
    let config: Config =
        serde_json::from_slice(bytes).context("read SAM3 tracker decoder config")?;
    let decoder = config.mask_decoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a,[name] if name == "Sam3TrackerModel"))
            && decoder
                .model_type
                .as_deref()
                .is_none_or(|name| matches!(name, "" | "sam3_tracker_mask_decoder"))
            && decoder.auto_map.is_none(),
        "SAM3 tracker two-way attention requires original tracker and mask decoder configs without custom code"
    );
    let root_dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let dtype = declared_dtype(decoder.dtype.as_deref(), decoder.torch_dtype.as_deref())?;
    ensure!(
        [root_dtype, dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 tracker two-way attention requires original Float32 weights, got model dtype {root_dtype:?} and decoder dtype {dtype:?}"
    );
    Ok(decoder)
}

impl Decoder {
    fn bind(self, source: &AdmittedSafeTensors) -> Result<TwoWaySpatialAttention> {
        let width = self.hidden_size.unwrap_or(NonZeroUsize::new(256).unwrap());
        let c = width.get();
        let heads = self
            .num_attention_heads
            .unwrap_or(NonZeroUsize::new(8).unwrap());
        let rate = self.attention_downsample_rate.map_or(2, NonZeroUsize::get);
        let d = c / rate;
        let depth = self.num_hidden_layers.map_or(2, NonZeroUsize::get);
        let inner = self.mlp_dim.map_or(2048, NonZeroUsize::get);
        ensure!(
            depth <= 64
                && d > 0
                && c.is_multiple_of(heads.get())
                && d.is_multiple_of(heads.get())
                && [c, inner].into_iter().all(|n| i64::try_from(n).is_ok()),
            "SAM3 tracker width={c}, heads={heads}, downsample_rate={rate}, mlp_dim={inner}, layers={depth} must give positive Int64 widths divisible by heads and at most 64 layers"
        );
        let namespace = decoder_namespace(source)?;
        let transformer = format!("{namespace}transformer.");
        let mut roles = Roles::in_namespace(
            source,
            &transformer,
            "layer_norm_final_attn.weight",
            Some(DataType::Float32),
        )?;
        let layers = (0..depth)
            .map(|i| {
                let stem = |name: &str| format!("layers.{i}.{name}");
                Ok(TwoWaySpatialLayer {
                    self_attention: attention(&mut roles, &stem("self_attn"), c, c)?,
                    token_to_image: attention(
                        &mut roles,
                        &stem("cross_attn_token_to_image"),
                        c,
                        d,
                    )?,
                    image_to_token: attention(
                        &mut roles,
                        &stem("cross_attn_image_to_token"),
                        c,
                        d,
                    )?,
                    norms: [
                        norm(&mut roles, &stem("layer_norm1"), c)?,
                        norm(&mut roles, &stem("layer_norm2"), c)?,
                        norm(&mut roles, &stem("layer_norm3"), c)?,
                        norm(&mut roles, &stem("layer_norm4"), c)?,
                    ],
                    mlp: feed_forward(&mut roles, &stem("mlp"), c, inner, c, depth)?,
                })
            })
            .collect::<Result<_>>()?;
        let final_attention = attention(&mut roles, "final_attn_token_to_image", c, d)?;
        let final_norm = norm(&mut roles, "layer_norm_final_attn", c)?;
        if let Some(key) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected SAM3 tracker transformer tensor {transformer}{key}; restore the weights matching the layer configuration"
            );
        }
        Ok(TwoWaySpatialAttention {
            width,
            heads,
            layers,
            final_attention,
            final_norm,
        })
    }
}

fn decoder_namespace(source: &AdmittedSafeTensors) -> Result<&'static str> {
    let namespaces = ["mask_decoder.", "tracker_model.mask_decoder."];
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        for (found, prefix) in present.iter_mut().zip(namespaces) {
            *found |= key.starts_with(prefix);
        }
    }
    match present {
        [true, false] => Ok(namespaces[0]),
        [false, true] => Ok(namespaces[1]),
        _ => anyhow::bail!(
            "SAM3 tracker requires exactly one original mask_decoder namespace (canonical/wrapped presence: {present:?}); restore a complete, unmixed checkpoint"
        ),
    }
}

fn attention(
    roles: &mut Roles<'_>,
    name: &str,
    width: usize,
    inner: usize,
) -> Result<PromptAttention> {
    Ok(PromptAttention {
        query: linear(roles, &format!("{name}.q_proj"), inner, width)?,
        key: linear(roles, &format!("{name}.k_proj"), inner, width)?,
        value: linear(roles, &format!("{name}.v_proj"), inner, width)?,
        output: linear(roles, &format!("{name}.o_proj"), width, inner)?,
    })
}

fn feed_forward(
    roles: &mut Roles<'_>,
    name: &str,
    input: usize,
    hidden: usize,
    output: usize,
    depth: usize,
) -> Result<SpatialFeedForward> {
    Ok(SpatialFeedForward {
        input: linear(roles, &format!("{name}.proj_in"), hidden, input)?,
        middle: (0..depth.saturating_sub(2))
            .map(|i| linear(roles, &format!("{name}.layers.{i}"), hidden, hidden))
            .collect::<Result<_>>()?,
        output: linear(roles, &format!("{name}.proj_out"), output, hidden)?,
    })
}
