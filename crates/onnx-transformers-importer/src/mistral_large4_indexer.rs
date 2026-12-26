//! Source binding for one full indexer in the original FP8 consolidated checkpoint.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, ShardIndex, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    component::TensorBinding,
    models::temperature_indexer::TemperatureIndexer,
    nn::{LayerNorm, Linear, TiledFp8Weight},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const INDEX: &str = "consolidated.safetensors.index.json";
const ROLES: [&str; 10] = [
    "wq_b.weight",
    "wq_b.qscale_weight",
    "q_input_norm.weight",
    "q_input_norm.bias",
    "wk.weight",
    "k_norm.weight",
    "k_norm.bias",
    "weights_proj.weight",
    "ssmax_scaling.s",
    "ssmax_scaling.b",
];
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("mistral_large4_text")
    .with_explicit_component("import_mistral_large4_indexer_checkpoint");

#[derive(Deserialize)]
struct Config {
    transformers_weights: String,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    quantization_config: Quantization,
    text_config: Text,
}

#[derive(Deserialize)]
struct Quantization {
    activation_scheme: String,
    quant_method: String,
    weight_block_size: [NonZeroUsize; 2],
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    index_n_heads: NonZeroUsize,
    index_head_dim: NonZeroUsize,
    index_topk: NonZeroUsize,
    qk_rope_head_dim: NonZeroUsize,
    indexer_types: Vec<String>,
    no_rope_layers: Vec<u8>,
}

pub struct ImportedMistralLarge4Indexer {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub index_topk: NonZeroUsize,
    pub rotary_prefix: Option<NonZeroUsize>,
}

/// Import one original full indexer. Provide unpadded current hidden states,
/// position IDs, per-query physical-key visibility, and optional source rotary
/// factors. The component does not run MLA, share selections, or maintain KV.
pub fn import_mistral_large4_indexer_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedMistralLarge4Indexer> {
    ensure!(
        options.context_limit.is_none(),
        "Mistral Large 4 indexer uses explicit visibility; omit context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "mistral_large4",
        "Mistral Large 4 indexer requires the original mistral_large4 parent configuration"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read original Mistral Large 4 indexer configuration")?;
    let t = &cfg.text_config;
    let depth = t.num_hidden_layers.get();
    ensure!(
        t.model_type == "mistral_large4_text"
            && cfg.transformers_weights == INDEX
            && cfg.quantization_config.quant_method == "fp8"
            && cfg.quantization_config.activation_scheme == "dynamic",
        "Mistral Large 4 indexer requires the original consolidated text profile with dynamic FP8 projection"
    );
    ensure!(
        t.indexer_types.len() == depth
            && t.indexer_types
                .iter()
                .all(|k| matches!(k.as_str(), "full" | "shared"))
            && t.no_rope_layers.len() == depth
            && t.no_rope_layers.iter().all(|&n| n <= 1)
            && layer < depth,
        "Mistral Large 4 indexer layer {layer} requires matching full/shared and 0/1 rotary schedules for depth {depth}"
    );
    ensure!(
        t.indexer_types[layer] == "full",
        "Mistral Large 4 layer {layer} shares an earlier indexer; select a full indexer layer"
    );
    let rotary = (t.no_rope_layers[layer] == 1).then_some(t.qk_rope_head_dim);
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?.context(
        "Mistral Large 4 indexer requires the original declared floating activation dtype",
    )?;
    ensure!(
        matches!(
            dtype,
            DataType::BFloat16 | DataType::Float16 | DataType::Float32
        ),
        "unsupported Mistral Large 4 indexer dtype {dtype:?}; use the original floating config"
    );
    let (h, n, d) = (
        t.hidden_size.get(),
        t.index_n_heads.get(),
        t.index_head_dim.get(),
    );
    let q = n
        .checked_mul(d)
        .context("Mistral Large 4 index query width overflow")?;
    let tile = cfg.quantization_config.weight_block_size;
    ensure!(
        q.is_multiple_of(tile[0].get()) && h.is_multiple_of(tile[1].get()),
        "Mistral Large 4 index query [{q}, {h}] must contain complete FP8 tiles {tile:?}"
    );
    let names = ROLES.map(|key| format!("layers.{layer}.attention.indexer.{key}"));
    let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
        directory,
        INDEX,
        64 * 1024 * 1024,
    )?)
    .context("read original Mistral Large 4 consolidated SafeTensors index")?;
    let source = index.open_selected(
        directory,
        names.iter().map(String::as_str),
        admission.clone(),
    )?;
    let tensors: std::collections::BTreeMap<_, _> = source.tensors().collect();
    let param = |i: usize, dtype, shape: &[usize]| -> Result<Parameter> {
        let name = &names[i];
        let t = tensors
            .get(name.as_str())
            .with_context(|| format!("missing original Mistral Large 4 tensor {name:?}"))?;
        ensure!(
            t.shape == shape && t.dtype == dtype,
            "Mistral Large 4 tensor {name:?} has {:?} {:?}, expected {dtype:?} {shape:?}; restore the original consolidated weights",
            t.dtype,
            t.shape
        );
        Ok(Parameter::new(TensorBinding {
            name: name.clone(),
            storage_dtype: dtype,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        }))
    };
    let model = TemperatureIndexer {
        hidden: t.hidden_size,
        heads: t.index_n_heads,
        head_width: t.index_head_dim,
        budget: t.index_topk,
        rotary_prefix: rotary,
        dtype,
        query_norm: LayerNorm::new(
            param(2, dtype, &[h])?,
            Some(param(3, dtype, &[h])?),
            1e-6,
            dtype,
        )?,
        key_norm: LayerNorm::new(
            param(5, dtype, &[d])?,
            Some(param(6, dtype, &[d])?),
            1e-6,
            dtype,
        )?,
        query: TiledFp8Weight::new(
            param(0, DataType::Float8E4M3FN, &[q, h])?,
            param(
                1,
                DataType::Float32,
                &[q / tile[0].get(), h / tile[1].get()],
            )?,
            tile,
        )?,
        key: Linear::new(param(4, dtype, &[d, h])?, None, DataType::Float32)?,
        head_weights: Linear::new(param(7, dtype, &[n, h])?, None, DataType::Float32)?,
        temperature_scale: param(8, dtype, &[n])?,
        temperature_bias: param(9, dtype, &[n])?,
    };
    let graph = model
        .build(options.graph_limits)
        .context("build the Mistral Large 4 dynamic FP8 token indexer")?;
    let (artifact, weights) = bind_component(
        "mistral_large4_indexer",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMistralLarge4Indexer {
        graph: artifact.into_parts().0,
        weights,
        index_topk: t.index_topk,
        rotary_prefix: rotary,
    })
}
