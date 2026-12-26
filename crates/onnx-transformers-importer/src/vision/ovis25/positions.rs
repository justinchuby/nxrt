use super::*;
use nxrt_mobius::models::packed_bicubic_positions::PackedBicubicPositions;

const NAMESPACE: &str = "visual_tokenizer.vit.vision_model.embeddings.position_embedding.";
pub(super) const KEY: &str =
    "visual_tokenizer.vit.vision_model.embeddings.position_embedding.weight";

pub struct ImportedOvis25Positions {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    hidden: usize,
    merge: usize,
}

/// Metadata for one image or video grid.
pub struct Ovis25PositionInputs {
    pub grid_hw: [i64; 2],
    pub position_order: Vec<i64>,
}

impl ImportedOvis25Positions {
    /// Derive raster indices in processor merge order and repeat once per frame.
    pub fn prepare_inputs(
        &self,
        patch_shape: [usize; 2],
        grid_thw: [usize; 3],
        max_position_elements: usize,
    ) -> Result<Ovis25PositionInputs> {
        prepare_inputs(
            patch_shape,
            grid_thw,
            self.hidden,
            self.merge,
            max_position_elements,
        )
    }
}

pub(super) fn prepare_inputs(
    patch_shape: [usize; 2],
    grid_thw: [usize; 3],
    hidden: usize,
    merge: usize,
    max_position_elements: usize,
) -> Result<Ovis25PositionInputs> {
    let [t, h, w] = grid_thw;
    ensure!(
        t > 0 && h > 0 && w > 0 && h.is_multiple_of(merge) && w.is_multiple_of(merge),
        "Ovis2.5 grid {grid_thw:?} needs positive extents and spatial dimensions divisible by hidden_stride {merge}; supply the processor grid"
    );
    let rows = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(t))
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Ovis2.5 position grid row count exceeds Int64; split the input")?;
    ensure!(
        patch_shape == [rows, hidden],
        "Ovis2.5 position grid {grid_thw:?} needs patch_hidden_states [{rows}, {hidden}], got {patch_shape:?}; use matching projected patch rows"
    );
    ensure!(
        rows.checked_mul(hidden)
            .is_some_and(|n| n <= max_position_elements),
        "Ovis2.5 position grid exceeds the {max_position_elements}-element budget; split the input or reduce its spatial grid"
    );
    let mut position_order = Vec::with_capacity(rows);
    for _ in 0..t {
        position_order.extend(merge_coordinates(h, w, merge).map(|[y, x]| (y * w + x) as i64));
    }
    Ok(Ovis25PositionInputs {
        grid_hw: [h as i64, w as i64],
        position_order,
    })
}

/// Import original Ovis2.5 bicubic positions for one image or video grid.
/// Feed projected `patch_hidden_states` and metadata from `prepare_inputs`.
pub fn import_ovis25_positions_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25Positions> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 positions do not use a text context_limit; omit it"
    );
    let cfg = Parent::read(directory)?;
    let merge = cfg
        .vit_config
        .hidden_stride
        .context(
            "missing Ovis2.5 vit_config.hidden_stride; restore the original processor patch order",
        )?
        .get();
    let source = open_component_weights(directory, NAMESPACE, &[KEY], admission.clone())?;
    let positions = bind_positions(&cfg, &source)?;
    let dtype = positions.table.binding().storage_dtype;
    let graph = positions
        .build(options.graph_limits)
        .context("build the original Ovis2.5 bicubic positional embedding graph")?;
    let (graph, weights) = bind_graph("ovis25_positions", graph, &source, admission)?;
    Ok(ImportedOvis25Positions {
        graph,
        weights,
        dtype,
        hidden: cfg.vit_config.hidden_size.get(),
        merge,
    })
}

pub(super) fn bind_positions(
    cfg: &Parent,
    source: &nxrt_loader::AdmittedSafeTensors,
) -> Result<PackedBicubicPositions> {
    let v = &cfg.vit_config;
    ensure!(
        v.preserve_original_pe == Some(true),
        "Ovis2.5 bicubic positions require vit_config.preserve_original_pe=true; use the original learned-position profile"
    );
    let image = v
        .image_size
        .context(
            "missing Ovis2.5 vit_config.image_size; restore the original positional grid geometry",
        )?
        .get();
    let patch = v.patch_size.get();
    let side = image / patch;
    let rows = side.checked_mul(side).filter(|&n| n > 0)
        .context("Ovis2.5 original position grid must be positive and fit a tensor shape; check image_size and patch_size")?;
    let hidden = v.hidden_size.get();
    let mut roles = Roles::in_namespace(source, NAMESPACE, "weight", cfg.dtype()?)?;
    let table = roles.take_parameter("weight", &[rows, hidden])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Ovis2.5 position tensor {:?}; restore the original learned table",
        roles.source.keys().next()
    );
    Ok(PackedBicubicPositions { table, side })
}
