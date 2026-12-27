use super::*;
use crate::vision::fused_frame_block::FusedFrameBlockSpec;
use nxrt_mobius::{
    models::grid_rotary_vision::affine_frame_block::AffineFrameBlock, nn::Activation,
};

const MLP: [&str; 2] = ["mlp.fc1", "mlp.fc2"];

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
    let namespace = cfg.key(&format!("blocks.{layer}."));
    let keys = block_keys(&cfg, layer);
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

pub(super) fn block_keys(cfg: &Parent, layer: usize) -> [String; 12] {
    FusedFrameBlockSpec::roles(MLP, &cfg.key(&format!("blocks.{layer}.")))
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
    FusedFrameBlockSpec {
        width,
        heads,
        intermediate: mlp,
        epsilon: v.layer_norm_eps.unwrap_or(1e-5),
        activation: Activation::GeluErf,
        mlp: MLP,
    }
    .bind(source, &cfg.key(&format!("blocks.{layer}.")), cfg.dtype()?)
}
