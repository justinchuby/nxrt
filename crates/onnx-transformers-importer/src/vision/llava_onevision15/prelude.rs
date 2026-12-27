use super::*;
use nxrt_mobius::models::grid_rotary_vision::frame_prelude::PackedFramePrelude;

pub(super) fn keys(cfg: &Parent) -> [String; 4] {
    [
        cfg.key(&format!("{}class_embedding", cfg.class_prefix())),
        cfg.key(&format!("{}class_pos_emb", cfg.class_prefix())),
        cfg.key("pre_layernorm.weight"),
        cfg.key("pre_layernorm.bias"),
    ]
}

/// Import Rice-ViT's per-frame class token, learned rotary angles and pre-LayerNorm.
/// Pass checkpoint-dtype patches, Float32 half-head factors, and an Int64
/// `frame_pack` map using zero for class rows and one-based patch indices.
pub fn import_llava_onevision15_frame_prelude_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "LLaVA OneVision 1.5 frame prelude does not use a text context_limit"
    );
    let cfg = Parent::read(directory)?;
    let keys = keys(&cfg);
    let source = open_component(
        directory,
        &cfg.key("pre_layernorm."),
        &keys.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let model = bind_prelude(&cfg, &source)?;
    let graph = model
        .build(options.graph_limits)
        .context("build the LLaVA OneVision 1.5 frame prelude")?;
    bind_graph("llava_onevision15_frame_prelude", graph, &source, admission)
}

pub(super) fn bind_prelude(
    cfg: &Parent,
    source: &AdmittedSafeTensors,
) -> Result<PackedFramePrelude> {
    let v = &cfg.vision_config;
    let width = v.hidden_size.get();
    let heads = v
        .num_heads
        .context(
            "missing vision_config.num_heads; restore the original Rice-ViT attention geometry",
        )?
        .get();
    ensure!(
        width.is_multiple_of(heads) && (width / heads).is_multiple_of(4),
        "Rice-ViT hidden_size {width} and num_heads {heads} must give a head width divisible by four; restore the original axial rotary geometry"
    );
    let half_head = width / heads / 2;
    let class = |name| format!("{}{name}", cfg.class_prefix());
    let mut roles =
        Roles::in_namespace(source, cfg.prefix, &class("class_embedding"), cfg.dtype()?)?;
    let model = PackedFramePrelude {
        class_token: roles.take_parameter(&class("class_embedding"), &[width])?,
        class_angles: roles.take_parameter(&class("class_pos_emb"), &[1, half_head])?,
        scale: roles.take_parameter("pre_layernorm.weight", &[width])?,
        bias: roles.take_parameter("pre_layernorm.bias", &[width])?,
        width,
        half_head,
        epsilon: v.layer_norm_eps.unwrap_or(1e-5),
        dtype: roles.dtype,
    };
    ensure!(
        !roles
            .source
            .keys()
            .any(|key| key.starts_with("pre_layernorm.")),
        "unexpected Rice-ViT pre_layernorm tensor; restore the original affine checkpoint parameters"
    );
    Ok(model)
}
