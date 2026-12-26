use super::*;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        affine_frame_block::{AffineFrameBlock, FrameQkv},
        segmented::PackedAttentionPrecision,
    },
    nn::{Activation, LayerNorm, Linear},
};

const ROLES: [&str; 12] = [
    "norm1.weight",
    "norm1.bias",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "norm2.weight",
    "norm2.bias",
    "mlp.fc1.weight",
    "mlp.fc1.bias",
    "mlp.fc2.weight",
    "mlp.fc2.bias",
];

/// Import one original Rice-ViT block by zero-based checkpoint layer index.
/// Feed packed class/patch rows, Float32 half-head factors and frame IDs.
pub fn import_llava_onevision15_frame_block_checkpoint(
    directory: &Path,
    layer: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "LLaVA OneVision 1.5 frame blocks do not use a text context_limit"
    );
    let cfg = Parent::read(directory)?;
    let depth = depth(&cfg.vision_config)?;
    ensure!(
        layer < depth,
        "Rice-ViT layer index {layer} is outside configured depth {depth}; select a layer below {depth}"
    );
    let namespace = format!("visual.blocks.{layer}.");
    let keys = block_keys(layer);
    let keys = keys.each_ref().map(String::as_str);
    let source = open_component(directory, &namespace, &keys, admission.clone())?;
    let block = bind_block(&cfg, &source, layer)?;
    let graph = block
        .build(options.graph_limits)
        .with_context(|| format!("build the LLaVA OneVision 1.5 frame block {layer}"))?;
    bind_graph("llava_onevision15_frame_block", graph, &source, admission)
}

pub(super) fn depth(v: &Vision) -> Result<usize> {
    Ok(v.depth
        .context("missing vision_config.depth; restore the original Rice-ViT layer count")?
        .get())
}

pub(super) fn block_keys(layer: usize) -> [String; ROLES.len()] {
    ROLES.map(|role| format!("visual.blocks.{layer}.{role}"))
}

pub(super) fn bind_block(
    cfg: &Parent,
    source: &AdmittedSafeTensors,
    layer: usize,
) -> Result<AffineFrameBlock> {
    let v = &cfg.vision_config;
    ensure!(
        v.hidden_act.as_deref().is_none_or(|act| act == "gelu"),
        "Rice-ViT block needs exact GELU; unsupported vision_config.hidden_act {:?}",
        v.hidden_act
    );
    let width = v.hidden_size.get();
    let heads = v
        .num_heads
        .context("missing vision_config.num_heads; restore original Rice-ViT attention geometry")?
        .get();
    let mlp = v
        .intermediate_size
        .context("missing vision_config.intermediate_size; restore original Rice-ViT MLP geometry")?
        .get();
    let triple = width
        .checked_mul(3)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Rice-ViT QKV width must fit Int64; restore original hidden_size")?;
    let namespace = format!("visual.blocks.{layer}.");
    let mut roles = Roles::in_namespace(source, &namespace, "attn.qkv.weight", cfg.dtype()?)?;
    let dtype = roles.dtype;
    let eps = v.layer_norm_eps.unwrap_or(1e-5);
    let norm = |roles: &mut Roles<'_>, name| -> Result<_> {
        Ok(LayerNorm::new(
            roles.take_parameter(&format!("{name}.weight"), &[width])?,
            Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
            eps,
            DataType::Float32,
        )?)
    };
    let linear = |roles: &mut Roles<'_>, name, input, output| -> Result<_> {
        Ok(Linear::new(
            roles.take_parameter(&format!("{name}.weight"), &[output, input])?,
            Some(roles.take_parameter(&format!("{name}.bias"), &[output])?),
            DataType::Float32,
        )?)
    };
    let block = AffineFrameBlock {
        attention_norm: norm(&mut roles, "norm1")?,
        qkv: FrameQkv::Fused(linear(&mut roles, "attn.qkv", width, triple)?),
        attention_out: linear(&mut roles, "attn.proj", width, width)?,
        ffn_norm: norm(&mut roles, "norm2")?,
        ffn_in: linear(&mut roles, "mlp.fc1", width, mlp)?,
        ffn_out: linear(&mut roles, "mlp.fc2", mlp, width)?,
        activation: Activation::GeluErf,
        attention_precision: PackedAttentionPrecision::Source,
        heads,
        dtype,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected Rice-ViT block tensor {:?} under {namespace}; restore original checkpoint tensors",
        roles.source.keys().next()
    );
    Ok(block)
}
