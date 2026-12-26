use super::{
    ImageFamily,
    geometry::{activation, attention, linear, norm, validate_layers},
};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::spatial_query_decoder::{SpatialQueryDecoder, SpatialQueryLayer},
    nn::{Activation, Linear, Mlp},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    detr_decoder_config: Option<Decoder>,
}

#[derive(Deserialize, Default)]
struct Decoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_queries: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    #[serde(alias = "num_hidden_layers")]
    num_layers: Option<usize>,
    hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3DetrDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
    pub num_queries: usize,
}

/// Import `Sam3Model` DETR decoding on the single detector feature level.
/// Feed encoded `vision_features` and `vision_positions` in BHWC raster
/// order, plus the prepared `prompt_features` and Boolean `prompt_mask`.
pub fn import_sam3_detr_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3DetrDecoder> {
    let bytes = vision_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind(&bytes, &source, "")?;
    let width = component.width.get();
    let num_queries = component.queries.get();
    let graph = component
        .build(options.graph_limits)
        .context("build the SAM3 single-level DETR decoder")?;
    let (artifact, weights) = bind_component(
        "sam3_detr_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3DetrDecoder {
        graph: artifact.into_parts().0,
        weights,
        width,
        num_queries,
    })
}

pub(super) fn bind(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<SpatialQueryDecoder> {
    let family = ImageFamily::read(bytes)?;
    let decoder_type = match family {
        ImageFamily::Standard => "sam3_detr_decoder",
        ImageFamily::LiteText => "sam3_lite_text_detr_decoder",
    };
    let config: Config = serde_json::from_slice(bytes).context("read SAM3 DETR decoder config")?;
    let decoder = config.detr_decoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == family.architecture()))
            && decoder
                .model_type
                .as_deref()
                .is_none_or(|name| name == decoder_type)
            && decoder.auto_map.is_none(),
        "SAM3 DETR decoder requires original {} and {decoder_type} configs without custom code",
        family.architecture()
    );
    let root_dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let dtype = declared_dtype(decoder.dtype.as_deref(), decoder.torch_dtype.as_deref())?;
    ensure!(
        [root_dtype, dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 DETR decoder requires original Float32 weights; got model dtype {root_dtype:?} and decoder dtype {dtype:?}"
    );
    let width = decoder.hidden_size.unwrap_or(256);
    let inner = decoder.intermediate_size.unwrap_or(2048);
    let depth = decoder.num_layers.unwrap_or(6);
    let heads = decoder
        .num_attention_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    let queries = decoder
        .num_queries
        .unwrap_or(NonZeroUsize::new(200).unwrap());
    let width_type = validate_layers(width, inner, heads, depth)?;
    let position_width = width
        .checked_mul(2)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("SAM3 DETR position projection width must fit ONNX Int64")?;
    ensure!(
        width.is_multiple_of(4) && queries.get() < i64::MAX as usize,
        "SAM3 DETR needs hidden_size divisible by four and an Int64 query count with room for presence"
    );
    let activation = activation(decoder.hidden_act.as_deref())?;
    let namespace = format!("{prefix}detr_decoder.");
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "query_embed.weight",
        Some(DataType::Float32),
    )?;
    let layers = (0..depth)
        .map(|i| {
            let name = |role: &str| format!("layers.{i}.{role}");
            Ok(SpatialQueryLayer {
                self_attention: attention(&mut roles, &name("self_attn"), width)?,
                prompt_attention: attention(&mut roles, &name("text_cross_attn"), width)?,
                vision_attention: attention(&mut roles, &name("vision_cross_attn"), width)?,
                norms: [
                    norm(&mut roles, &name("self_attn_layer_norm"), width)?,
                    norm(&mut roles, &name("text_cross_attn_layer_norm"), width)?,
                    norm(&mut roles, &name("vision_cross_attn_layer_norm"), width)?,
                    norm(&mut roles, &name("mlp_layer_norm"), width)?,
                ],
                mlp: Mlp::new(
                    linear(&mut roles, &name("mlp.fc1"), inner, width)?,
                    linear(&mut roles, &name("mlp.fc2"), width, inner)?,
                    activation,
                )?,
            })
        })
        .collect::<Result<_>>()?;
    let component = SpatialQueryDecoder {
        width: width_type,
        heads,
        queries,
        layers,
        query_embed: roles.take_parameter("query_embed.weight", &[queries.get(), width])?,
        references: roles.take_parameter("reference_points.weight", &[queries.get(), 4])?,
        presence: roles.take_parameter("presence_token.weight", &[1, width])?,
        query_position: two_layer(&mut roles, "ref_point_head", width, width, position_width)?,
        box_bias: [
            two_layer(&mut roles, "box_rpb_embed_x", heads.get(), width, 2)?,
            two_layer(&mut roles, "box_rpb_embed_y", heads.get(), width, 2)?,
        ],
        output_norm: norm(&mut roles, "output_layer_norm", width)?,
        box_head: three_layer(&mut roles, "box_head", 4, width)?,
        presence_norm: norm(&mut roles, "presence_layer_norm", width)?,
        presence_head: three_layer(&mut roles, "presence_head", 1, width)?,
    };
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SAM3 DETR decoder tensor {key:?}; restore original decoder weights"
        );
    }
    Ok(component)
}

fn two_layer(
    roles: &mut Roles<'_>,
    name: &str,
    out: usize,
    hidden: usize,
    input: usize,
) -> Result<Mlp> {
    Ok(Mlp::new(
        linear(roles, &format!("{name}.layer1"), hidden, input)?,
        linear(roles, &format!("{name}.layer2"), out, hidden)?,
        Activation::Relu,
    )?)
}

fn three_layer(
    roles: &mut Roles<'_>,
    name: &str,
    out: usize,
    hidden: usize,
) -> Result<[Linear; 3]> {
    Ok([
        linear(roles, &format!("{name}.layer1"), hidden, hidden)?,
        linear(roles, &format!("{name}.layer2"), hidden, hidden)?,
        linear(roles, &format!("{name}.layer3"), out, hidden)?,
    ])
}
