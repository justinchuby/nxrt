use super::*;
use crate::vision::merge_coordinates;
use nxrt_mobius::models::grid_rotary_vision::{
    GridRotaryLayout, tapped_frame_tower::TappedFrameTower,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f64>,
}

pub struct ImportedCohereCompassVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 4],
    pub deepstack_layers: Vec<usize>,
    layout: GridRotaryLayout,
    position_side: usize,
}

pub struct CohereCompassVisionInputs {
    pub positions: CohereCompassPositionInputs,
    pub position_yx: Vec<[i64; 2]>,
    pub frame_ids: Vec<i64>,
}

impl ImportedCohereCompassVision {
    /// Derive all packed metadata and cap each dense attention or interpolation intermediate.
    pub fn prepare_inputs(
        &self,
        pixel_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_interpolation_elements: usize,
        max_attention_elements: usize,
    ) -> Result<CohereCompassVisionInputs> {
        self.layout
            .validate_inputs(pixel_shape, grid_thw, usize::MAX)?;
        let rows = pixel_shape[0];
        ensure!(
            rows.checked_mul(rows)
                .and_then(|n| n.checked_mul(self.layout.heads))
                .is_some_and(|n| n <= max_attention_elements),
            "Compass dense attention for {rows} patch rows and {} heads exceeds the {max_attention_elements}-element budget; split the media batch",
            self.layout.heads
        );
        let positions = positions::prepare_inputs(
            self.layout,
            self.position_side,
            rows,
            grid_thw,
            max_interpolation_elements,
        )?;
        let mut position_yx = Vec::with_capacity(rows);
        let mut frame_ids = Vec::with_capacity(rows);
        let mut frame = 0;
        for &[t, h, w] in grid_thw {
            let (h, w) = (h as usize, w as usize);
            for _ in 0..t {
                position_yx.extend(
                    merge_coordinates(h, w, self.layout.spatial_merge)
                        .map(|[y, x]| [y as i64, x as i64]),
                );
                frame_ids.extend(std::iter::repeat_n(frame, h * w));
                frame += 1;
            }
        }
        Ok(CohereCompassVisionInputs {
            positions,
            position_yx,
            frame_ids,
        })
    }
}

/// Import original Compass vision from prepared patches through the final and DeepStack mergers.
pub fn import_cohere_compass_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCohereCompassVision> {
    ensure!(
        options.context_limit.is_none(),
        "Compass vision does not use a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let depth = v
        .depth
        .context("missing Compass vision depth; restore the original architecture")?
        .get();
    ensure!(
        depth <= options.graph_limits.max_nodes,
        "Compass vision depth {depth} exceeds the graph node budget; adjust the budget or restore the original architecture"
    );
    let spec = block::spec(&v)?;
    let merge = v
        .spatial_merge_size
        .context("missing Compass spatial_merge_size; restore the original patch group geometry")?
        .get();
    let nested = v.rope_parameters.as_ref().and_then(|r| r.rope_theta);
    let theta = nested.or(v.rope_theta).unwrap_or(10_000.);
    ensure!(
        theta.is_finite()
            && theta > 0.
            && nested.zip(v.rope_theta).is_none_or(|(a, b)| a == b)
            && v.rope_parameters
                .as_ref()
                .and_then(|r| r.rope_type.as_deref())
                .is_none_or(|t| t == "axial"),
        "Compass vision requires axial rotary with a consistent positive rope_theta; restore the original config"
    );
    let layers = merger::taps(&v);
    ensure!(
        layers.windows(2).all(|pair| pair[0] < pair[1])
            && layers.last().is_none_or(|&layer| layer < depth),
        "Compass deepstack_visual_indexes {layers:?} must be strictly increasing and below depth {depth}"
    );
    let patch = format!("{prefix}patch_embed.proj.");
    let position = format!("{prefix}pos_embed.");
    let final_ns = merger::namespace(prefix, CohereCompassMerger::Final);
    let block_ns = (0..depth)
        .map(|i| format!("{prefix}blocks.{i}."))
        .collect::<Vec<_>>();
    let tap_ns = (0..layers.len())
        .map(|i| merger::namespace(prefix, CohereCompassMerger::DeepStack(i)))
        .collect::<Vec<_>>();
    let keys = [
        format!("{patch}weight"),
        format!("{patch}bias"),
        format!("{position}weight"),
    ]
    .into_iter()
    .chain(merger::keys(&final_ns))
    .chain(block_ns.iter().flat_map(|ns| block::keys(ns)))
    .chain(tap_ns.iter().flat_map(|ns| merger::keys(ns)))
    .collect::<Vec<_>>();
    let names = keys.iter().map(String::as_str).collect::<Vec<_>>();
    let source = open_component_weights(directory, prefix, &names, admission.clone())?;
    ensure!(
        source
            .tensors()
            .filter(|(key, _)| key.starts_with(prefix))
            .count()
            == keys.len(),
        "Compass checkpoint does not contain exactly the configured vision tensors under {prefix:?}; restore the original vision checkpoint"
    );
    let (stem, patch_shape) = bind_stem(&v, &source, &patch, dtype)?;
    let (positions, position_side) = positions::bind_positions(&v, &source, &position, dtype)?;
    let blocks = block_ns
        .iter()
        .map(|ns| spec.bind(&source, ns, dtype))
        .collect::<Result<_>>()?;
    let taps = layers
        .iter()
        .zip(tap_ns.iter())
        .enumerate()
        .map(|(slot, (&layer, ns))| {
            Ok((
                layer,
                merger::geometry(&v, CohereCompassMerger::DeepStack(slot))?
                    .bind(&source, ns, dtype)?,
            ))
        })
        .collect::<Result<_>>()?;
    let merger =
        merger::geometry(&v, CohereCompassMerger::Final)?.bind(&source, &final_ns, dtype)?;
    let layout = GridRotaryLayout {
        patch_width: stem.patch_width(),
        hidden_width: spec.width,
        output_width: merger.output.output_width(),
        heads: spec.heads,
        spatial_merge: merge,
    };
    let dtype = stem.dtype();
    let graph = TappedFrameTower {
        stem,
        positions,
        blocks,
        merger,
        taps,
        theta,
    }
    .build(options.graph_limits)
    .context("build the complete Compass vision and DeepStack graph")?;
    let (graph, weights) = bind_graph("cohere_compass_vision", graph, &source, admission)?;
    Ok(ImportedCohereCompassVision {
        graph,
        weights,
        dtype,
        patch_shape,
        deepstack_layers: layers.to_vec(),
        layout,
        position_side,
    })
}
