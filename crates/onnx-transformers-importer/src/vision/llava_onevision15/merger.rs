use super::*;
use nxrt_mobius::{
    models::grid_rotary_vision::patch_merger::{AxialPatchMerger, LayerNormPlacement, PatchNorm},
    nn::Linear,
};

const NAMESPACE: &str = "merger.";
pub(super) const KEYS: [&str; 6] = [
    "merger.ln_q.weight",
    "merger.ln_q.bias",
    "merger.mlp.0.weight",
    "merger.mlp.0.bias",
    "merger.mlp.2.weight",
    "merger.mlp.2.bias",
];

/// Import Rice-ViT's pre-shuffle LayerNorm and grouped projector.
/// Feed checkpoint-dtype rows grouped in processor merge order.
pub fn import_llava_onevision15_merger_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "LLaVA OneVision 1.5 merger does not use a text context_limit"
    );
    let cfg = Parent::read(directory)?;
    let geometry = MergerGeometry::read(&cfg.vision_config)?;
    let keys = KEYS.map(|key| cfg.key(key));
    let source = open_component(
        directory,
        &cfg.key(NAMESPACE),
        &keys.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let merger = geometry.bind(&cfg, &source)?;
    let graph = merger
        .build(options.graph_limits)
        .context("build the LLaVA OneVision 1.5 patch merger")?;
    bind_graph("llava_onevision15_merger", graph, &source, admission)
}

pub(super) struct MergerGeometry {
    pub(super) side: usize,
    out: usize,
    wide: usize,
    group: usize,
}

impl MergerGeometry {
    pub(super) fn read(vision: &Vision) -> Result<Self> {
        let side = vision.spatial_merge_size
        .context("missing vision_config.spatial_merge_size; restore the original Rice-ViT merge geometry")?.get();
        let out = vision
            .out_hidden_size
            .context(
                "missing vision_config.out_hidden_size; restore the original Rice-ViT output width",
            )?
            .get();
        let hidden = vision.hidden_size.get();
        let group = side.checked_mul(side).context("vision_config.spatial_merge_size squared overflows; restore the original Rice-ViT merge geometry")?;
        let wide = group
            .checked_mul(hidden)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("LLaVA OneVision 1.5 merged projection width must fit Int64")?;
        Ok(Self {
            side,
            out,
            wide,
            group,
        })
    }

    pub(super) fn bind(
        &self,
        cfg: &Parent,
        source: &AdmittedSafeTensors,
    ) -> Result<AxialPatchMerger> {
        let vision = &cfg.vision_config;
        let hidden = vision.hidden_size.get();
        let Self {
            out, wide, group, ..
        } = *self;
        let namespace = cfg.key(NAMESPACE);
        let mut roles = Roles::in_namespace(source, &namespace, "ln_q.weight", cfg.dtype()?)?;
        let dtype = roles.dtype;
        let norm = PatchNorm::Layer {
            scale: roles.take_parameter("ln_q.weight", &[hidden])?,
            bias: roles.take_parameter("ln_q.bias", &[hidden])?,
            epsilon: vision.layer_norm_eps.unwrap_or(1e-5),
            placement: LayerNormPlacement::PerPatch,
        };
        let mut linear = |name, out| -> Result<_> {
            Ok(Linear::new(
                roles.take_parameter(&format!("{name}.weight"), &[out, wide])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
                DataType::Float32,
            )?)
        };
        let merger = AxialPatchMerger {
            hidden,
            group,
            dtype,
            norm,
            input: linear("mlp.0", wide)?,
            output: linear("mlp.2", out)?,
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected LLaVA OneVision 1.5 merger tensor {:?}; restore the original affine projection",
            roles.source.keys().next()
        );
        Ok(merger)
    }
}
