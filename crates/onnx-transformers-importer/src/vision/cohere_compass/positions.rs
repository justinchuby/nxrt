use super::*;
use crate::vision::merge_coordinates;
use nxrt_mobius::models::grid_rotary_vision::{
    GridRotaryLayout, patch_positions::BilinearPatchPositions,
};

pub struct ImportedCohereCompassPositions {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    layout: GridRotaryLayout,
    side: usize,
}

pub struct CohereCompassPositionInputs {
    pub interp_indices: Vec<[i64; 4]>,
    pub interp_weights: Vec<[f32; 4]>,
}

impl ImportedCohereCompassPositions {
    /// Derive four taps per patch in processor merge order, for one or more grids.
    /// The budget caps the `[patches, 4, hidden]` interpolation intermediate.
    pub fn prepare_inputs(
        &self,
        patch_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_interpolation_elements: usize,
    ) -> Result<CohereCompassPositionInputs> {
        self.layout
            .validate_inputs(patch_shape, grid_thw, usize::MAX)?;
        prepare_inputs(
            self.layout,
            self.side,
            patch_shape[0],
            grid_thw,
            max_interpolation_elements,
        )
    }
}

pub(super) fn prepare_inputs(
    layout: GridRotaryLayout,
    side: usize,
    rows: usize,
    grid_thw: &[[i64; 3]],
    max_interpolation_elements: usize,
) -> Result<CohereCompassPositionInputs> {
    let width = layout.hidden_width;
    ensure!(
        rows.checked_mul(4)
            .and_then(|n| n.checked_mul(width))
            .is_some_and(|n| n <= max_interpolation_elements),
        "Compass interpolation for {rows} patch rows at width {width} exceeds the {max_interpolation_elements}-element budget; split the media batch"
    );
    let mut interp_indices = Vec::with_capacity(rows);
    let mut interp_weights = Vec::with_capacity(rows);
    let last = side - 1;
    let axis = |coordinate: usize, extent: usize| {
        let src = coordinate as f32 * last as f32 / (extent - 1).max(1) as f32;
        let floor = src.floor();
        let lo = (floor as usize).min(last);
        let hi = (lo + 1).min(last);
        let alpha = src - floor;
        ([lo, hi], [1. - alpha, 1. - (alpha - 1.).abs()])
    };
    for &[t, h, w] in grid_thw {
        let (h, w) = (h as usize, w as usize);
        for _ in 0..t {
            for [y, x] in merge_coordinates(h, w, layout.spatial_merge) {
                let ([lo_y, hi_y], [top, bottom]) = axis(y, h);
                let ([lo_x, hi_x], [left, right]) = axis(x, w);
                let (lo_y, hi_y) = (lo_y * side, hi_y * side);
                interp_indices
                    .push([lo_y + lo_x, lo_y + hi_x, hi_y + lo_x, hi_y + hi_x].map(|n| n as i64));
                interp_weights.push([top * left, top * right, bottom * left, bottom * right]);
            }
        }
    }
    Ok(CohereCompassPositionInputs {
        interp_indices,
        interp_weights,
    })
}

/// Import original Compass learned positions for packed, projected patch rows.
pub fn import_cohere_compass_positions_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCohereCompassPositions> {
    ensure!(
        options.context_limit.is_none(),
        "Compass vision positions do not use a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let hidden = v.hidden_size.get();
    let merge = v
        .spatial_merge_size
        .context("missing Compass spatial_merge_size; restore the original patch group geometry")?
        .get();
    let namespace = format!("{prefix}pos_embed.");
    let key = format!("{namespace}weight");
    let source = open_component_weights(directory, &namespace, &[&key], admission.clone())?;
    let (positions, side) = bind_positions(&v, &source, &namespace, dtype)?;
    let dtype = positions.table.binding().storage_dtype;
    let graph = positions
        .build(options.graph_limits)
        .context("build the Compass bilinear position graph")?;
    let (graph, weights) = bind_graph("cohere_compass_positions", graph, &source, admission)?;
    let layout = GridRotaryLayout {
        patch_width: hidden,
        hidden_width: hidden,
        output_width: hidden,
        heads: 1,
        spatial_merge: merge,
    };
    Ok(ImportedCohereCompassPositions {
        graph,
        weights,
        dtype,
        layout,
        side,
    })
}

pub(super) fn bind_positions(
    v: &Vision,
    source: &nxrt_loader::AdmittedSafeTensors,
    namespace: &str,
    dtype: Option<DataType>,
) -> Result<(BilinearPatchPositions, usize)> {
    let rows = v.num_position_embeddings.map_or(2304, NonZeroUsize::get);
    let side = rows.isqrt();
    ensure!(
        side * side == rows && i64::try_from(rows).is_ok(),
        "Compass num_position_embeddings {rows} must be an Int64-sized perfect square; restore the original learned grid"
    );
    let hidden = v.hidden_size.get();
    let mut roles = Roles::in_namespace(source, namespace, "weight", dtype)?;
    let table = roles.take_parameter("weight", &[rows, hidden])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Compass position tensor {:?}; restore the original pos_embed.weight",
        roles.source.keys().next()
    );
    Ok((BilinearPatchPositions { table }, side))
}
