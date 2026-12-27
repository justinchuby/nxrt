use super::*;
use nxrt_mobius::models::grid_rotary_vision::{
    GridRotaryLayout, class_frame_tower::ClassFrameTower,
};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f64>,
}

pub struct ImportedLlavaOnevision15Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 3],
    layout: GridRotaryLayout,
}

/// Packed graph inputs in addition to processor-order `pixel_values`.
pub struct LlavaOnevision15VisionInputs {
    pub position_yx: Vec<[i64; 2]>,
    pub frame_pack: Vec<i64>,
    pub frame_ids: Vec<i64>,
    pub patch_rows: Vec<i64>,
}

impl ImportedLlavaOnevision15Vision {
    /// Derive frame-local coordinates and class insertion from the processor grid.
    /// Cap the element count of a dense attention score tensor before allocating.
    pub fn prepare_inputs(
        &self,
        pixel_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_attention_elements: usize,
    ) -> Result<LlavaOnevision15VisionInputs> {
        self.layout
            .validate_inputs(pixel_shape, grid_thw, usize::MAX)?;
        let patches = pixel_shape[0];
        let packed = grid_thw
            .iter()
            .try_fold(patches, |n, grid| n.checked_add(grid[0] as usize))
            .context("Rice-ViT patch and class row count overflow; split the media batch")?;
        ensure!(
            packed
                .checked_mul(packed)
                .and_then(|n| n.checked_mul(self.layout.heads))
                .is_some_and(|n| n <= max_attention_elements),
            "Rice-ViT dense attention for {packed} class and patch rows and {} heads exceeds the {max_attention_elements}-element budget; split the media batch or reduce its grid",
            self.layout.heads,
        );
        let mut inputs = LlavaOnevision15VisionInputs {
            position_yx: Vec::with_capacity(patches),
            frame_pack: Vec::with_capacity(packed),
            frame_ids: Vec::with_capacity(packed),
            patch_rows: Vec::with_capacity(patches),
        };
        let merge = self.layout.spatial_merge as i64;
        let mut frame = 0i64;
        for &[t, h, w] in grid_thw {
            for _ in 0..t {
                inputs.frame_pack.push(0);
                inputs.frame_ids.push(frame);
                for y in 0..h / merge {
                    for x in 0..w / merge {
                        for dy in 0..merge {
                            for dx in 0..merge {
                                inputs.position_yx.push([y * merge + dy, x * merge + dx]);
                                inputs.patch_rows.push(inputs.frame_pack.len() as i64);
                                inputs.frame_pack.push(inputs.position_yx.len() as i64);
                                inputs.frame_ids.push(frame);
                            }
                        }
                    }
                }
                frame += 1;
            }
        }
        Ok(inputs)
    }
}

/// Import the complete Rice-ViT vision tower from a standalone or parent checkpoint.
/// Feed flattened Float32 processor patches with metadata from `prepare_inputs`.
pub fn import_llava_onevision15_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLlavaOnevision15Vision> {
    ensure!(
        options.context_limit.is_none(),
        "LLaVA OneVision 1.5 vision does not use a text context_limit"
    );
    let cfg = Parent::read(directory)?;
    let v = &cfg.vision_config;
    let depth = block::depth(v)?;
    ensure!(
        depth <= 512 && depth <= options.graph_limits.max_nodes,
        "Rice-ViT vision depth {depth} exceeds the import limit; restore the original layer count or adjust the graph node budget"
    );
    let geom = merger::MergerGeometry::read(v)?;
    let nested_theta = v.rope_parameters.as_ref().and_then(|r| r.rope_theta);
    let theta = nested_theta.or(v.rope_theta).unwrap_or(10_000.);
    let heads = v
        .num_heads
        .context("missing vision_config.num_heads; restore original Rice-ViT attention geometry")?
        .get();
    let width = v.hidden_size.get();
    ensure!(
        width.is_multiple_of(heads)
            && (width / heads).is_multiple_of(4)
            && v.head_dim.is_none_or(|d| d.get() == width / heads)
            && v.rope_parameters
                .as_ref()
                .and_then(|r| r.rope_type.as_deref())
                .is_none_or(|t| t == "axial")
            && nested_theta.zip(v.rope_theta).is_none_or(|(a, b)| a == b)
            && theta.is_finite()
            && theta > 0.,
        "Rice-ViT needs axial rotary with a head width divisible by four and a consistent positive rope_theta; restore the original vision_config"
    );
    let keys = [cfg.key(WEIGHT)]
        .into_iter()
        .chain(prelude::keys(&cfg))
        .chain(merger::KEYS.map(|key| cfg.key(key)))
        .chain((0..depth).flat_map(|layer| block::block_keys(&cfg, layer)))
        .collect::<Vec<_>>();
    let allowed = keys.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let keys = keys.iter().map(String::as_str).collect::<Vec<_>>();
    let source = open_component(directory, cfg.prefix, &keys, admission.clone())?;
    if let Some((unexpected, _)) = source
        .tensors()
        .find(|(key, _)| key.starts_with(cfg.prefix) && !allowed.contains(key))
    {
        anyhow::bail!(
            "unexpected Rice-ViT checkpoint tensor {unexpected:?}; restore the original vision tower tensors"
        );
    }
    let (stem, patch_shape) = bind_stem(&cfg, &source)?;
    let prelude = prelude::bind_prelude(&cfg, &source)?;
    let merger = geom.bind(&cfg, &source)?;
    let blocks = (0..depth)
        .map(|i| block::bind_block(&cfg, &source, i))
        .collect::<Result<_>>()?;
    let dtype = stem.dtype();
    let layout = GridRotaryLayout {
        patch_width: stem.patch_width(),
        hidden_width: width,
        output_width: merger.output.output_width(),
        heads,
        spatial_merge: geom.side,
    };
    let graph = ClassFrameTower {
        stem,
        prelude,
        blocks,
        merger,
        theta,
    }
    .build(options.graph_limits)
    .context("build the complete LLaVA OneVision 1.5 Rice-ViT graph")?;
    let (graph, weights) = bind_graph("llava_onevision15_vision", graph, &source, admission)?;
    Ok(ImportedLlavaOnevision15Vision {
        graph,
        weights,
        dtype,
        patch_shape,
        layout,
    })
}
