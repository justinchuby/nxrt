use super::step3p7_projector::validate_auto_map;
use crate::{
    CONFIG, EMBEDDING, HEAD, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    clipped_swiglu::ClippedSwiGlu,
    dense::WavelengthRamp,
    embedding::build_placeholder_embeddings,
    head_gated_readout::HeadGatedReadout,
    normalized_qkv::{NormalizedQkv, SplitRotary},
    ordered_experts::OrderedExperts,
    rms_lm_readout::{RmsLmReadout, build_rms_lm_readout},
    rounded_causal_attention::{
        OffsetRmsBlock, OffsetRmsFfn, RoundedCausalAttention, RoundedDecoderLayer, RoutedFfn,
        build_rounded_decoder,
    },
};
use nxrt_mobius::nn::{CorrectedSigmoidRouter, Linear, build_corrected_sigmoid_router};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    image_token_id: i64,
    text_config: Text,
    auto_map: Option<BTreeMap<String, String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    rms_norm_eps: Option<f32>,
    num_hidden_layers: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    share_expert_dim: Option<NonZeroUsize>,
    moe_layers_enum: Option<MoeLayers>,
    swiglu_limits_shared: Option<Vec<Option<f32>>>,
    moe_num_experts: Option<NonZeroUsize>,
    moe_top_k: Option<NonZeroUsize>,
    need_fp32_gate: Option<bool>,
    use_moe_router_bias: Option<bool>,
    moe_router_activation: Option<String>,
    moe_router_scaling_factor: Option<f32>,
    moe_intermediate_size: Option<NonZeroUsize>,
    swiglu_limits: Option<Vec<Option<f32>>>,
    num_attention_heads: Option<NonZeroUsize>,
    num_attention_groups: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    layer_types: Option<Vec<String>>,
    attention_other_setting: Option<SlidingAttention>,
    use_head_wise_attn_gate: Option<bool>,
    rope_theta: Option<LayerValues<f64>>,
    partial_rotary_factor: Option<f64>,
    partial_rotary_factors: Option<Vec<f64>>,
    rope_scaling: Option<RopeScaling>,
    yarn_only_types: Option<Vec<String>>,
    max_position_embeddings: Option<NonZeroUsize>,
    sliding_window: Option<NonZeroUsize>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LayerValues<T> {
    One(T),
    Many(Vec<T>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeScaling {
    rope_type: String,
    factor: f64,
    original_max_position_embeddings: NonZeroUsize,
    low_freq_factor: f64,
    high_freq_factor: f64,
}
#[derive(Deserialize)]
struct SlidingAttention {
    attention_type: Option<String>,
    num_attention_heads: NonZeroUsize,
    num_attention_groups: Option<NonZeroUsize>,
}

pub struct ImportedStep3p7Qkv {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Build the selected layer's causal attention over already-rotated Q/K and V.
/// Feedback uses the generic append KV contract; local layers mask older keys
/// without truncating the returned cache. This graph has no checkpoint weights.
pub fn import_step3p7_attention_context_checkpoint(
    directory: &Path,
    options: ImportOptions,
    layer: usize,
) -> Result<crate::ComponentArtifact> {
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let (heads, width, local) = text.head_geometry(layer)?;
    let kv_heads = text.kv_heads(local)?;
    let dtype = cfg
        .dtype()?
        .context("Step3.7 attention context requires the original text dtype declaration")?;
    text.attention_context([heads, kv_heads, width], local.is_some(), dtype, options)?
        .build(layer, options.graph_limits)
        .context("build Step3.7 causal attention with typed append KV feedback")
}

impl Text {
    fn attention_context(
        &self,
        [heads, kv_heads, width]: [NonZeroUsize; 3],
        local: bool,
        dtype: DataType,
        options: ImportOptions,
    ) -> Result<RoundedCausalAttention> {
        let released_limit = self
            .max_position_embeddings
            .context("Step3.7 attention context requires max_position_embeddings")?;
        let context_limit = options
            .context_limit
            .map_or(released_limit, |n| n.min(released_limit));
        let window = local
            .then(|| {
                self.sliding_window
                    .context("Step3.7 sliding attention requires a positive sliding_window")
            })
            .transpose()?;
        Ok(RoundedCausalAttention {
            heads,
            kv_heads,
            width,
            dtype,
            context_limit,
            window,
        })
    }
}

const QKV_KEYS: [&str; 5] = [
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
];
const READOUT_KEYS: [&str; 2] = ["g_proj.weight", "o_proj.weight"];

/// Import one layer's Q/K/V projections and offset RMS on Q and K.
/// Feed already normalized `hidden_states`; outputs are in batch/token/head/lane order.
pub fn import_step3p7_qkv_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7Qkv> {
    import_qkv(directory, admission, options, layer, false)
}

/// Import normalized QKV and apply layer-specific RoPE. Pass Int64
/// `position_ids` alongside `hidden_states`. V is unrotated.
pub fn import_step3p7_rotary_qkv_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7Qkv> {
    import_qkv(directory, admission, options, layer, true)
}

fn import_qkv(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
    rotate: bool,
) -> Result<ImportedStep3p7Qkv> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 QKV projection does not take context_limit"
    );
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let hidden = text.geometry()?.1;
    let (heads, width, local) = text.head_geometry(layer)?;
    let kv = text.kv_heads(local)?;
    let prefix = format!("model.layers.{layer}.self_attn.");
    let names = QKV_KEYS.map(|key| format!("{prefix}{key}"));
    let source = open_text_shards(
        directory,
        &names.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let mut roles = Roles::in_namespace(&source, &prefix, QKV_KEYS[0], cfg.dtype()?)?;
    let dtype = roles.dtype;
    let qkv = bind_qkv(
        &mut roles,
        hidden,
        heads,
        kv,
        width,
        text.rms_norm_eps.unwrap_or(1e-5),
    )?;
    let graph = if rotate {
        qkv.build_with_rotary(
            &text.rotary(layer, width, local.is_some())?,
            options.graph_limits,
        )
    } else {
        qkv.build(options.graph_limits)
    }
    .context("build Step3.7 QKV projection, head normalization and optional rotary")?;
    let (artifact, weights) = bind_component(
        "step3p7_qkv",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Qkv {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

fn bind_qkv(
    roles: &mut Roles<'_>,
    hidden: usize,
    heads: NonZeroUsize,
    kv: NonZeroUsize,
    width: NonZeroUsize,
    epsilon: f32,
) -> Result<NormalizedQkv> {
    ensure!(
        heads.get().is_multiple_of(kv.get()),
        "Step3.7 query heads {heads} must be divisible by KV heads {kv}"
    );
    let q = heads
        .get()
        .checked_mul(width.get())
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Step3.7 query width must fit Int64")?;
    let kv = kv.get() * width.get();
    let keys = QKV_KEYS;
    ensure!(
        ![
            "q_proj.bias",
            "k_proj.bias",
            "v_proj.bias",
            "q_norm.bias",
            "k_norm.bias"
        ]
        .iter()
        .any(|key| roles.source.contains_key(key)),
        "Step3.7 QKV requires original biasless projections and RMS scales"
    );
    let dtype = roles.dtype;
    Ok(NormalizedQkv::new(
        [
            roles.take_parameter(keys[0], &[q, hidden])?,
            roles.take_parameter(keys[1], &[kv, hidden])?,
            roles.take_parameter(keys[2], &[kv, hidden])?,
        ],
        [
            roles.take_parameter(keys[3], &[width.get()])?,
            roles.take_parameter(keys[4], &[width.get()])?,
        ],
        width,
        epsilon,
        1.,
        dtype,
    )?)
}

pub struct ImportedStep3p7AttentionReadout {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub heads: NonZeroUsize,
    pub head_width: NonZeroUsize,
}

/// Import a layer's head gate and output projection. Feed normalized
/// `hidden_states` and pre-gate `attention_context` in checkpoint dtype,
/// with the context flattened in head-major order within each token.
pub fn import_step3p7_attention_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7AttentionReadout> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 attention readout does not take context_limit"
    );
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let hidden = text.geometry()?.1;
    let (heads, head_width, _) = text.head_geometry(layer)?;
    ensure!(
        text.use_head_wise_attn_gate == Some(true),
        "Step3.7 attention readout requires use_head_wise_attn_gate=true"
    );
    let prefix = format!("model.layers.{layer}.self_attn.");
    let keys = READOUT_KEYS;
    let names = keys.map(|key| format!("{prefix}{key}"));
    let source = open_text_shards(
        directory,
        &names.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let mut roles = Roles::in_namespace(&source, &prefix, keys[0], cfg.dtype()?)?;
    let dtype = roles.dtype;
    let graph = bind_attention_readout(&mut roles, hidden, heads, head_width)?
        .build(options.graph_limits)
        .context("build Step3.7 head-wise sigmoid gate and output projection")?;
    let (artifact, weights) = bind_component(
        "step3p7_attention_readout",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7AttentionReadout {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        heads,
        head_width,
    })
}

fn bind_attention_readout(
    roles: &mut Roles<'_>,
    hidden: usize,
    heads: NonZeroUsize,
    head_width: NonZeroUsize,
) -> Result<HeadGatedReadout> {
    let width = heads
        .get()
        .checked_mul(head_width.get())
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Step3.7 attention context width must fit Int64")?;
    ensure!(
        !roles.source.contains_key("g_proj.bias") && !roles.source.contains_key("o_proj.bias"),
        "Step3.7 attention readout requires the original biasless gate and output projection"
    );
    let dtype = roles.dtype;
    Ok(HeadGatedReadout::new(
        roles.take_parameter(READOUT_KEYS[0], &[heads.get(), hidden])?,
        roles.take_parameter(READOUT_KEYS[1], &[hidden, width])?,
        head_width,
        dtype,
    )?)
}

/// Import one complete gated attention branch, without input norm or residual.
/// Pass normalized `hidden_states`, positions, and the layer's append KV inputs.
pub fn import_step3p7_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(crate::ComponentArtifact, Arc<WeightStore>)> {
    import_attention_or_block(directory, admission, options, layer, None)
}

/// Import one non-routed decoder layer, including norms, residuals and KV feedback.
/// Feed pre-layer `hidden_states` in checkpoint dtype, `position_ids`, and prior KV.
pub fn import_step3p7_dense_block_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(crate::ComponentArtifact, Arc<WeightStore>)> {
    import_attention_or_block(directory, admission, options, layer, Some(false))
}

/// Import a complete MoE decoder layer with its shared and routed expert branches.
pub fn import_step3p7_routed_block_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(crate::ComponentArtifact, Arc<WeightStore>)> {
    import_attention_or_block(directory, admission, options, layer, Some(true))
}

fn import_attention_or_block(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
    routed_block: Option<bool>,
) -> Result<(crate::ComponentArtifact, Arc<WeightStore>)> {
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let ffn = routed_block.map(|_| text.ffn_geometry(layer)).transpose()?;
    if let Some((_, _, routed)) = ffn {
        ensure!(
            Some(routed) == routed_block,
            "Step3.7 layer {layer} routed={routed}; select the corresponding dense or routed block importer"
        );
    }
    let names = attention_keys(layer, ffn.map(|(_, _, routed)| routed));
    let source = open_text_shards(
        directory,
        &names.iter().map(String::as_str).collect::<Vec<_>>(),
        admission.clone(),
    )?;
    let (attention, qkv, rotary, readout) = bind_attention(&cfg, layer, options, &source)?;
    let (artifact, name) = if let Some(geometry) = ffn {
        let block = bind_block(text, layer, &source, attention.dtype, geometry)?;
        (
            attention
                .build_block(&qkv, &rotary, &readout, &block, layer, options.graph_limits)
                .context("build Step3.7 decoder block with append KV feedback")?,
            if geometry.2 {
                "step3p7_routed_block"
            } else {
                "step3p7_dense_block"
            },
        )
    } else {
        (
            attention
                .build_projected(&qkv, &rotary, &readout, layer, options.graph_limits)
                .context("build Step3.7 composed gated attention with append KV feedback")?,
            "step3p7_attention",
        )
    };
    bind_component(name, artifact, &source, admission)
}

fn attention_keys(layer: usize, block: Option<bool>) -> Vec<String> {
    let prefix = format!("model.layers.{layer}.self_attn.");
    let mut names: Vec<_> = QKV_KEYS
        .into_iter()
        .chain(READOUT_KEYS)
        .map(|key| format!("{prefix}{key}"))
        .collect();
    let parent = format!("model.layers.{layer}.");
    let attn_norm = format!("{parent}input_layernorm.weight");
    let ffn_norm = format!("{parent}post_attention_layernorm.weight");
    let moe = format!("{parent}moe.");
    if let Some(routed) = block {
        let branch = if routed { "share_expert" } else { "mlp" };
        names.extend(FFN_KEYS.map(|key| format!("{parent}{branch}.{key}")));
        names.extend([attn_norm, ffn_norm]);
        if routed {
            names.extend(
                FFN_KEYS
                    .into_iter()
                    .chain(ROUTER_KEYS)
                    .map(|key| format!("{moe}{key}")),
            );
        }
    }
    names
}

fn bind_attention(
    cfg: &Config,
    layer: usize,
    options: ImportOptions,
    source: &AdmittedSafeTensors,
) -> Result<(
    RoundedCausalAttention,
    NormalizedQkv,
    SplitRotary,
    HeadGatedReadout,
)> {
    let text = &cfg.text_config;
    let hidden = text.geometry()?.1;
    let (heads, width, local) = text.head_geometry(layer)?;
    let kv = text.kv_heads(local)?;
    ensure!(
        text.use_head_wise_attn_gate == Some(true),
        "Step3.7 attention requires use_head_wise_attn_gate=true"
    );
    let prefix = format!("model.layers.{layer}.self_attn.");
    let mut roles = Roles::in_namespace(source, &prefix, QKV_KEYS[0], cfg.dtype()?)?;
    let dtype = roles.dtype;
    let qkv = bind_qkv(
        &mut roles,
        hidden,
        heads,
        kv,
        width,
        text.rms_norm_eps.unwrap_or(1e-5),
    )?;
    let readout = bind_attention_readout(&mut roles, hidden, heads, width)?;
    let rotary = text.rotary(layer, width, local.is_some())?;
    let attention = text.attention_context([heads, kv, width], local.is_some(), dtype, options)?;
    Ok((attention, qkv, rotary, readout))
}

fn bind_block(
    text: &Text,
    layer: usize,
    source: &AdmittedSafeTensors,
    dtype: DataType,
    (inner, clip, routed): (usize, Option<f32>, bool),
) -> Result<OffsetRmsBlock> {
    let hidden = text.geometry()?.1;
    let parent = format!("model.layers.{layer}.");
    let branch = if routed { "share_expert" } else { "mlp" };
    let mlp_prefix = format!("{parent}{branch}.");
    let mut mlp_roles = Roles::in_namespace(source, &mlp_prefix, FFN_KEYS[0], Some(dtype))?;
    let ffn = bind_ffn(&mut mlp_roles, hidden, inner, clip)?;
    let mut scales = Roles::in_namespace(source, &parent, "input_layernorm.weight", Some(dtype))?;
    let ffn = if routed {
        let moe = format!("{parent}moe.");
        let (router, _) = bind_router(text, source, &moe, hidden, Some(dtype))?;
        let (experts, _) = bind_experts(text, layer, source, &moe, hidden, Some(dtype))?;
        OffsetRmsFfn::Routed(Box::new(RoutedFfn {
            shared: ffn,
            router,
            experts,
        }))
    } else {
        OffsetRmsFfn::Dense(ffn)
    };
    Ok(OffsetRmsBlock {
        attention_norm: scales.take_parameter("input_layernorm.weight", &[hidden])?,
        ffn_norm: scales.take_parameter("post_attention_layernorm.weight", &[hidden])?,
        epsilon: text.rms_norm_eps.unwrap_or(1e-5),
        scale_offset: 1.,
        ffn,
    })
}

/// Import all main Step 3.7 Flash decoder layers, starting at Float32
/// `inputs_embeds` and returning logits and each layer's append KV feedback.
/// The separate image-placeholder graph supplies the embeddings. Optional
/// next-token proposal layers are excluded. Give large expert stacks a
/// sufficient `options.graph_limits.max_nodes` construction budget.
pub fn import_step3p7_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(crate::ComponentArtifact, Arc<WeightStore>)> {
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let (vocab, hidden) = text.geometry()?;
    let depth = text
        .num_hidden_layers
        .context("Step3.7 decoder requires num_hidden_layers")?
        .get();
    ensure!(
        depth <= 512,
        "Step3.7 decoder num_hidden_layers={depth} exceeds the 512-layer import bound"
    );
    let plans = (0..depth)
        .map(|i| text.ffn_geometry(i))
        .collect::<Result<Vec<_>>>()?;
    const NORM: &str = "model.norm.weight";
    let names: Vec<_> = plans
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, _, routed))| attention_keys(i, Some(routed)))
        .chain([NORM.into(), HEAD.into()])
        .collect();
    let source = open_text_shards(
        directory,
        &names.iter().map(String::as_str).collect::<Vec<_>>(),
        admission.clone(),
    )?;
    let mut roles = Roles::new(&source, NORM, cfg.dtype()?)?;
    let dtype = roles.dtype;
    ensure!(
        !roles.source.contains_key("lm_head.bias"),
        "Step3.7 decoder requires the original biasless vocabulary head"
    );
    let output = RmsLmReadout::new(
        roles.take_parameter(NORM, &[hidden])?,
        1.,
        text.rms_norm_eps.unwrap_or(1e-5),
        roles.take_parameter(HEAD, &[vocab, hidden])?,
        dtype,
    )?;
    let layers = plans
        .into_iter()
        .enumerate()
        .map(|(layer, plan)| {
            let (attention, qkv, rotary, readout) = bind_attention(&cfg, layer, options, &source)?;
            let block = bind_block(text, layer, &source, dtype, plan)?;
            Ok(RoundedDecoderLayer {
                attention,
                qkv,
                rotary,
                readout,
                block,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = build_rounded_decoder(&layers, &output, options.graph_limits)
        .context("build the Step3.7 main decoder; for large expert stacks set an adequate graph_limits.max_nodes budget")?;
    bind_component("step3p7_decoder", graph, &source, admission)
}

impl Text {
    fn kv_heads(&self, local: Option<&SlidingAttention>) -> Result<NonZeroUsize> {
        if let Some(local) = local {
            local.num_attention_groups
        } else {
            self.num_attention_groups
        }
        .context("Step3.7 attention requires num_attention_groups for the selected layer")
    }

    fn rotary(&self, layer: usize, head: NonZeroUsize, local: bool) -> Result<SplitRotary> {
        let depth = self
            .num_hidden_layers
            .context("Step3.7 rotary requires num_hidden_layers")?
            .get();
        let theta = match self.rope_theta.as_ref() {
            None => 10_000.,
            Some(LayerValues::One(theta)) => *theta,
            Some(LayerValues::Many(values)) => {
                ensure!(
                    values.len() == depth,
                    "Step3.7 rope_theta must contain {depth} entries"
                );
                values[layer]
            }
        };
        let fraction = if let Some(values) = &self.partial_rotary_factors {
            ensure!(
                values.len() == depth,
                "Step3.7 partial_rotary_factors must contain {depth} entries"
            );
            values[layer]
        } else {
            self.partial_rotary_factor.unwrap_or(1.)
        };
        let width = (head.get() as f64 * fraction) as usize;
        ensure!(
            theta.is_finite()
                && theta > 0.
                && fraction.is_finite()
                && fraction > 0.
                && fraction <= 1.
                && width > 0
                && width.is_multiple_of(2),
            "Step3.7 layer {layer} needs positive finite theta and a positive even rotary width within head width {head}"
        );
        let kind = if local {
            "sliding_attention"
        } else {
            "full_attention"
        };
        let scaled = self
            .yarn_only_types
            .as_ref()
            .is_none_or(|types| types.is_empty() || types.iter().any(|t| t == kind));
        let ramp = self
            .rope_scaling
            .as_ref()
            .filter(|_| scaled)
            .map(|r| {
                ensure!(
                    r.rope_type == "llama3",
                    "Step3.7 rotary scaling requires llama3, got {:?}",
                    r.rope_type
                );
                Ok(WavelengthRamp::new(
                    r.original_max_position_embeddings,
                    r.low_freq_factor,
                    r.high_freq_factor,
                    r.factor,
                )?)
            })
            .transpose()?;
        Ok(SplitRotary::new(
            NonZeroUsize::new(width).context("Step3.7 rotary width must be positive")?,
            theta,
            ramp,
        )?)
    }

    fn head_geometry(
        &self,
        layer: usize,
    ) -> Result<(NonZeroUsize, NonZeroUsize, Option<&SlidingAttention>)> {
        let depth = self
            .num_hidden_layers
            .context("Step3.7 attention requires num_hidden_layers")?
            .get();
        ensure!(
            depth <= 512 && layer < depth,
            "Step3.7 attention layer {layer} must be inside num_hidden_layers={depth}, at most 512"
        );
        let schedule = self
            .layer_types
            .as_deref()
            .context("Step3.7 attention requires the explicit layer_types schedule")?;
        ensure!(
            schedule.len() == depth
                && schedule
                    .iter()
                    .all(|kind| matches!(kind.as_str(), "full_attention" | "sliding_attention")),
            "Step3.7 layer_types must have {depth} full_attention or sliding_attention entries"
        );
        let (heads, local) = if schedule[layer] == "sliding_attention" {
            let local = self
                .attention_other_setting
                .as_ref()
                .context("Step3.7 sliding attention requires attention_other_setting")?;
            ensure!(
                local
                    .attention_type
                    .as_deref()
                    .is_none_or(|kind| kind == "sliding_attention"),
                "Step3.7 attention_other_setting must describe sliding_attention"
            );
            (local.num_attention_heads, Some(local))
        } else {
            (
                self.num_attention_heads
                    .context("Step3.7 full attention requires num_attention_heads")?,
                None,
            )
        };
        Ok((
            heads,
            self.head_dim
                .context("Step3.7 attention requires explicit head_dim")?,
            local,
        ))
    }
}
#[derive(Deserialize)]
#[serde(untagged)]
enum MoeLayers {
    Csv(String),
    Indices(Vec<usize>),
}

pub struct ImportedStep3p7FeedForward {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub shared_expert: bool,
}

/// Import the dense FFN of a non-MoE layer or the shared expert of a routed layer.
/// Feed checkpoint-dtype `hidden_states` after the block's FFN input norm.
/// `ffn_output` excludes the routed experts and the residual.
pub fn import_step3p7_feed_forward_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7FeedForward> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 feed-forward does not take context_limit"
    );
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let hidden = text.geometry()?.1;
    let (inner, limit, shared_expert) = text.ffn_geometry(layer)?;
    let branch = if shared_expert { "share_expert" } else { "mlp" };
    let prefix = format!("model.layers.{layer}.{branch}.");
    let names = FFN_KEYS.map(|key| format!("{prefix}{key}"));
    let source = open_text_shards(
        directory,
        &names.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let mut roles = Roles::in_namespace(&source, &prefix, FFN_KEYS[0], cfg.dtype()?)?;
    let dtype = roles.dtype;
    let graph = bind_ffn(&mut roles, hidden, inner, limit)?
        .build(options.graph_limits)
        .context("build Step3.7 SwiGLU feed-forward")?;
    let (artifact, weights) = bind_component(
        "step3p7_ffn",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7FeedForward {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        shared_expert,
    })
}

const FFN_KEYS: [&str; 3] = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"];

impl Text {
    fn ffn_geometry(&self, layer: usize) -> Result<(usize, Option<f32>, bool)> {
        let (depth, shared_expert) = self.routed_layer(layer)?;
        let inner = if shared_expert {
            self.share_expert_dim
        } else {
            self.intermediate_size
        }
        .filter(|n| i64::try_from(n.get()).is_ok())
        .context(
            "Step3.7 feed-forward needs the original Int64 share_expert_dim or intermediate_size",
        )?
        .get();
        let limit = match self.swiglu_limits_shared.as_deref() {
            None | Some([]) => None,
            Some(limits) => {
                ensure!(
                    limits.len() == depth
                        && limits.iter().flatten().all(|x| x.is_finite() && *x >= 0.),
                    "Step3.7 swiglu_limits_shared must have {depth} finite nonnegative or null layer entries"
                );
                limits[layer].filter(|x| *x != 0.)
            }
        };
        Ok((inner, limit, shared_expert))
    }
}

fn bind_ffn(
    roles: &mut Roles<'_>,
    hidden: usize,
    inner: usize,
    limit: Option<f32>,
) -> Result<ClippedSwiGlu> {
    let dtype = roles.dtype;
    let module = ClippedSwiGlu::new(
        roles.take_parameter(FFN_KEYS[0], &[inner, hidden])?,
        roles.take_parameter(FFN_KEYS[1], &[inner, hidden])?,
        roles.take_parameter(FFN_KEYS[2], &[hidden, inner])?,
        dtype,
        limit,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Step3.7 feed-forward weight {:?}; restore the original biasless projections",
        roles.source.keys().next()
    );
    Ok(module)
}

impl Text {
    fn routed_layer(&self, layer: usize) -> Result<(usize, bool)> {
        let depth = self
            .num_hidden_layers
            .context("Step3.7 layer selection requires num_hidden_layers")?
            .get();
        ensure!(
            depth <= 512 && layer < depth,
            "Step3.7 requires layer {layer} inside num_hidden_layers={depth}, with at most 512 layers"
        );
        let routed = match &self.moe_layers_enum {
            None => return Ok((depth, layer != 0)),
            Some(MoeLayers::Indices(indices)) => indices.clone(),
            Some(MoeLayers::Csv(csv)) => csv
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::parse::<usize>)
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("Step3.7 moe_layers_enum requires comma-separated layer indices")?,
        };
        ensure!(
            routed.iter().all(|&i| i < depth),
            "Step3.7 moe_layers_enum contains an index outside num_hidden_layers={depth}"
        );
        Ok((depth, routed.contains(&layer)))
    }
}

pub struct ImportedStep3p7Router {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import expert selection without executing the expert bank.
/// Feed checkpoint-dtype `hidden_states` after the FFN input norm. Outputs are
/// `selected_experts` (Int64) and `routing_weights` (Float32).
pub fn import_step3p7_router_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7Router> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 expert router does not take context_limit"
    );
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    ensure!(
        text.routed_layer(layer)?.1,
        "Step3.7 layer {layer} is dense and has no expert router"
    );
    let hidden = text.geometry()?.1;
    let prefix = format!("model.layers.{layer}.moe.");
    let names = ROUTER_KEYS.map(|key| format!("{prefix}{key}"));
    let source = open_text_shards(
        directory,
        &names.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let (router, dtype) = bind_router(text, &source, &prefix, hidden, cfg.dtype()?)?;
    let graph = build_corrected_sigmoid_router(
        router.router,
        router.correction,
        router.selected,
        router.scale,
        router.epsilon,
        dtype,
        options.graph_limits,
    )
    .context("build Step3.7 corrected sigmoid expert routing")?;
    let (artifact, weights) = bind_component(
        "step3p7_router",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Router {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}

const ROUTER_KEYS: [&str; 2] = ["gate.weight", "router_bias"];

fn bind_router(
    text: &Text,
    source: &AdmittedSafeTensors,
    prefix: &str,
    hidden: usize,
    dtype: Option<DataType>,
) -> Result<(CorrectedSigmoidRouter, DataType)> {
    ensure!(
        text.need_fp32_gate == Some(true)
            && text.use_moe_router_bias == Some(true)
            && text.moe_router_activation.as_deref() == Some("sigmoid"),
        "Step3.7 router import requires Float32 gate arithmetic and the released corrected sigmoid policy"
    );
    let experts = text
        .moe_num_experts
        .context("Step3.7 router requires moe_num_experts")?
        .get();
    let selected = text
        .moe_top_k
        .context("Step3.7 router requires moe_top_k")?
        .get();
    ensure!(
        selected <= experts && i64::try_from(experts).is_ok(),
        "Step3.7 moe_top_k={selected} must fit moe_num_experts={experts} and Int64 geometry"
    );
    let [gate, bias] = ROUTER_KEYS.map(|key| format!("{prefix}{key}"));
    let mut roles = Roles::new(source, &gate, dtype)?;
    let dtype = roles.dtype;
    let gate = Linear::new(
        roles.take_parameter(&gate, &[experts, hidden])?,
        None,
        DataType::Float32,
    )?;
    let correction =
        Roles::new(source, &bias, Some(DataType::Float32))?.take_parameter(&bias, &[experts])?;
    Ok((
        CorrectedSigmoidRouter {
            router: gate,
            correction,
            selected,
            scale: text.moe_router_scaling_factor.unwrap_or(1.),
            epsilon: 1e-20,
        },
        dtype,
    ))
}

pub struct ImportedStep3p7Experts {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    experts: NonZeroUsize,
    selected: NonZeroUsize,
}

impl ImportedStep3p7Experts {
    /// Validate external routing before dispatch; the matching router graph
    /// already emits distinct, in-range IDs under its input contract.
    pub fn validate_routes(&self, ids: &[i64], weights: &[f32]) -> Result<()> {
        let selected = self.selected.get();
        ensure!(
            ids.len() == weights.len() && ids.len().is_multiple_of(selected),
            "Step3.7 expert routing must supply {selected} IDs and weights per token"
        );
        for (row, ids) in ids.chunks_exact(selected).enumerate() {
            for (i, &id) in ids.iter().enumerate() {
                ensure!(
                    usize::try_from(id).is_ok_and(|id| id < self.experts.get())
                        && !ids[..i].contains(&id)
                        && weights[row * selected + i].is_finite()
                        && weights[row * selected + i] >= 0.,
                    "Step3.7 token {row} has invalid routed expert {id} or weight; pass distinct in-range IDs and finite nonnegative weights"
                );
            }
        }
        Ok(())
    }
}

/// Import a layer's routed expert bank, excluding routing and the shared expert.
/// Pass the router's `selected_experts` and `routing_weights` and the same
/// normalized `hidden_states`; returns checkpoint-dtype `routed_output`.
pub fn import_step3p7_experts_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<ImportedStep3p7Experts> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 routed expert bank does not take context_limit"
    );
    let cfg = Config::read(directory)?;
    let text = &cfg.text_config;
    let hidden = text.geometry()?.1;
    let prefix = format!("model.layers.{layer}.moe.");
    let names = FFN_KEYS.map(|key| format!("{prefix}{key}"));
    let source = open_text_shards(
        directory,
        &names.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let (bank, experts) = bind_experts(text, layer, &source, &prefix, hidden, cfg.dtype()?)?;
    let graph = bank
        .build(options.graph_limits)
        .context("build Step3.7 ordered routed-expert execution")?;
    let (artifact, weights) = bind_component(
        "step3p7_experts",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Experts {
        graph: artifact.into_parts().0,
        weights,
        dtype: bank.dtype,
        experts,
        selected: bank.selected,
    })
}

fn bind_experts(
    text: &Text,
    layer: usize,
    source: &AdmittedSafeTensors,
    prefix: &str,
    hidden: usize,
    dtype: Option<DataType>,
) -> Result<(OrderedExperts, NonZeroUsize)> {
    let (depth, routed) = text.routed_layer(layer)?;
    ensure!(
        routed,
        "Step3.7 layer {layer} is dense and has no routed expert bank"
    );
    let experts = text
        .moe_num_experts
        .context("Step3.7 expert bank requires moe_num_experts")?;
    let selected = text
        .moe_top_k
        .context("Step3.7 expert bank requires moe_top_k")?;
    let inner = text
        .moe_intermediate_size
        .context("Step3.7 expert bank requires moe_intermediate_size")?
        .get();
    let clip = match text.swiglu_limits.as_deref() {
        None | Some([]) => None,
        Some(limits) => {
            ensure!(
                limits.len() == depth && limits.iter().flatten().all(|x| x.is_finite() && *x >= 0.),
                "Step3.7 swiglu_limits must have {depth} finite nonnegative or null layer entries"
            );
            limits[layer].filter(|x| *x != 0.)
        }
    };
    let keys = FFN_KEYS;
    let mut roles = Roles::in_namespace(source, prefix, keys[0], dtype)?;
    let dtype = roles.dtype;
    Ok((
        OrderedExperts {
            gate: roles.take_parameter(keys[0], &[experts.get(), inner, hidden])?,
            up: roles.take_parameter(keys[1], &[experts.get(), inner, hidden])?,
            down: roles.take_parameter(keys[2], &[experts.get(), hidden, inner])?,
            selected,
            dtype,
            clip,
        },
        experts,
    ))
}

pub struct ImportedStep3p7Embeddings {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_token_id: i64,
}

/// Import Step 3.7 Flash's original text embedding and image-placeholder assembly.
/// Pass projected rows in token order, with each image's local crops before its
/// global rows. With no placeholders, pass a zero-row `projected_features` tensor.
/// `inputs_embeds` is Float32; this component does not run the language decoder.
pub fn import_step3p7_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedStep3p7Embeddings> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 embedding assembly does not use context_limit; set it on the decoder instead"
    );
    let cfg = Config::read(directory)?;
    let (vocab, hidden) = cfg.text_config.geometry()?;
    ensure!(
        usize::try_from(cfg.image_token_id).is_ok_and(|id| id < vocab),
        "Step3.7 image_token_id {} must be inside vocabulary {vocab}; restore the original tokenizer geometry",
        cfg.image_token_id
    );
    let dtype = cfg.dtype()?;
    let source = open_text_shards(directory, &[EMBEDDING], admission.clone())?;
    let mut roles = Roles::new(&source, EMBEDDING, dtype)?;
    let table = roles.take_parameter(EMBEDDING, &[vocab, hidden])?;
    let graph = build_placeholder_embeddings(
        table,
        cfg.image_token_id,
        feature_dtype,
        options.graph_limits,
    )
    .context("build Step3.7 image-placeholder assembly with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component("step3p7_embeddings", graph, &source, admission)?;
    Ok(ImportedStep3p7Embeddings {
        graph: artifact.into_parts().0,
        weights,
        image_token_id: cfg.image_token_id,
    })
}

pub struct ImportedStep3p7Readout {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import final RMS normalization and the original vocabulary head.
/// Pass checkpoint-dtype `hidden_states` before the final norm; returns `logits`.
pub fn import_step3p7_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Readout> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 readout does not use context_limit; set it on the decoder instead"
    );
    let cfg = Config::read(directory)?;
    let (vocab, hidden) = cfg.text_config.geometry()?;
    let epsilon = cfg.text_config.rms_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Step3.7 rms_norm_eps={epsilon} must be finite and positive"
    );
    const NORM: &str = "model.norm.weight";
    let source = open_text_shards(directory, &[NORM, HEAD], admission.clone())?;
    let mut roles = Roles::new(&source, NORM, cfg.dtype()?)?;
    ensure!(
        !roles.source.contains_key("lm_head.bias"),
        "Step3.7 readout requires the original biasless vocabulary head"
    );
    let dtype = roles.dtype;
    let graph = build_rms_lm_readout(
        roles.take_parameter(NORM, &[hidden])?,
        1.,
        epsilon,
        roles.take_parameter(HEAD, &[vocab, hidden])?,
        dtype,
        options.graph_limits,
    )
    .context("build Step3.7 RMS normalization and vocabulary projection")?;
    let (component, weights) = bind_component(
        "step3p7_readout",
        crate::ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Readout {
        graph: component.into_parts().0,
        weights,
        dtype,
    })
}

impl Config {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        let cfg: Self = serde_json::from_slice(&bytes)
            .context("read the original Step3.7 parent image token and text geometry")?;
        ensure!(
            cfg.model_type == "step3p7"
                && cfg.text_config.model_type == "step3p5"
                && cfg.architectures.as_deref().is_none_or(|a| {
                    a == ["Step3p7ForConditionalGeneration"] || a == ["Step3p7Model"]
                }),
            "Step3.7 text components require the original multimodal Step3.7 config with nested Step3p5 text"
        );
        validate_auto_map(cfg.auto_map.as_ref())?;
        Ok(cfg)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        let text = &self.text_config;
        Ok(
            declared_dtype(text.dtype.as_deref(), text.torch_dtype.as_deref())?.or(declared_dtype(
                self.dtype.as_deref(),
                self.torch_dtype.as_deref(),
            )?),
        )
    }
}

impl Text {
    fn geometry(&self) -> Result<(usize, usize)> {
        let (vocab, hidden) = (self.vocab_size.get(), self.hidden_size.get());
        ensure!(
            i64::try_from(vocab).is_ok() && i64::try_from(hidden).is_ok(),
            "Step3.7 text geometry requires vocabulary {vocab} and hidden width {hidden} to fit Int64"
        );
        Ok((vocab, hidden))
    }
}

fn open_text_shards(
    directory: &Path,
    keys: &[&str],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Step3.7 SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Step3.7 SafeTensors index")?;
        index
            .open_selected(directory, keys.iter().copied(), admission)
            .context("open Step3.7 text weights; restore the original shards named in the index")
    } else {
        open_checkpoint_weights(directory, admission)
    }
}
