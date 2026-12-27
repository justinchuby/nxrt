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

pub struct ImportedOvis25PositionTaps {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    side: usize,
    hidden: usize,
    merge: usize,
}

pub struct Ovis25PositionTaps {
    pub indices: Vec<[i64; 16]>,
    pub weights: Vec<[f32; 16]>,
}
pub(super) const STANDALONE_POSITION_KEY: &str = "embeddings.position_embedding.weight";

impl ImportedOvis25PositionTaps {
    /// Derive taps for one grid in processor merge-block order.
    /// The budget counts gathered scalar activations across all 16 taps.
    pub fn prepare_inputs(
        &self,
        patch_shape: [usize; 2],
        grid_thw: [usize; 3],
        max_elements: usize,
    ) -> Result<Ovis25PositionTaps> {
        prepare_taps(
            self.side,
            self.hidden,
            self.merge,
            patch_shape,
            grid_thw,
            max_elements,
        )
    }
}

pub(super) fn prepare_taps(
    side: usize,
    hidden: usize,
    merge: usize,
    patch_shape: [usize; 2],
    grid_thw: [usize; 3],
    max_elements: usize,
) -> Result<Ovis25PositionTaps> {
    check_tap_budget(patch_shape[0], hidden, max_elements)?;
    let order = prepare_inputs(patch_shape, grid_thw, hidden, merge, usize::MAX)?;
    let [_, h, w] = grid_thw;
    let mut taps = Ovis25PositionTaps::with_capacity(order.position_order.len());
    for raster in order.position_order {
        let raster = raster as usize;
        taps.push(side, [h, w], [raster / w, raster % w]);
    }
    Ok(taps)
}

pub(super) fn check_tap_budget(rows: usize, hidden: usize, max_elements: usize) -> Result<()> {
    ensure!(
        rows.checked_mul(hidden)
            .and_then(|n| n.checked_mul(16))
            .is_some_and(|n| n <= max_elements),
        "Ovis2.5 gathered position taps exceed the {max_elements}-element budget; split the input or reduce its grid"
    );
    Ok(())
}

impl Ovis25PositionTaps {
    pub(super) fn with_capacity(rows: usize) -> Self {
        Self {
            indices: Vec::with_capacity(rows),
            weights: Vec::with_capacity(rows),
        }
    }

    pub(super) fn push(&mut self, side: usize, [h, w]: [usize; 2], [row, col]: [usize; 2]) {
        let y = axis_taps(side, h, row);
        let x = axis_taps(side, w, col);
        self.indices.push(std::array::from_fn(|i| {
            (y[i / 4].0 * side + x[i % 4].0) as i64
        }));
        self.weights
            .push(std::array::from_fn(|i| y[i / 4].1 * x[i % 4].1));
    }
}

fn axis_taps(side: usize, target: usize, position: usize) -> [(usize, f32); 4] {
    let source = (position as f32 + 0.5) * side as f32 / target as f32 - 0.5;
    let base = source.floor();
    std::array::from_fn(|i| {
        let offset = i as i64 - 1;
        let index = (base as i64 + offset).clamp(0, side as i64 - 1) as usize;
        let d = (source - base - offset as f32).abs();
        let weight = if d <= 1. {
            (1.25 * d - 2.25) * d * d + 1.
        } else if d < 2. {
            ((-0.75 * d + 3.75) * d - 6.) * d + 3.
        } else {
            0.
        };
        (index, weight)
    })
}

/// Import the pinned standalone Ovis2.5 vision table and its explicit
/// source-precision tap arithmetic. This does not import the encoder.
pub fn import_ovis25_position_taps_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25PositionTaps> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 vision positions do not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = StandaloneVision::parse(&bytes)?;
    let source = open_component_weights(
        directory,
        "embeddings.position_embedding.",
        &[STANDALONE_POSITION_KEY],
        admission.clone(),
    )?;
    let model = bind_standalone(
        &cfg,
        &source,
        "embeddings.position_embedding.",
        cfg.dtype()?,
    )?;
    let graph = model
        .build_from_taps(options.graph_limits)
        .context("build pinned Ovis2.5 position tap arithmetic")?;
    let (graph, weights) = bind_graph("ovis25_position_taps", graph, &source, admission)?;
    Ok(ImportedOvis25PositionTaps {
        graph,
        weights,
        dtype: model.table.binding().storage_dtype,
        side: model.side,
        hidden: cfg.width(),
        merge: cfg.merge(),
    })
}

pub(super) fn bind_standalone(
    cfg: &StandaloneVision,
    source: &AdmittedSafeTensors,
    namespace: &str,
    declared: Option<DataType>,
) -> Result<PackedBicubicPositions> {
    let image = cfg.image_size.map_or(512, NonZeroUsize::get);
    let patch = cfg.patch_size.map_or(16, NonZeroUsize::get);
    let side = image / patch;
    let rows = side.checked_mul(side).filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context("Ovis2.5 position table needs a positive Int64 grid area; check image_size and patch_size")?;
    let mut roles = Roles::in_namespace(source, namespace, "weight", declared)?;
    let table = roles.take_parameter("weight", &[rows, cfg.width()])?;
    Ok(PackedBicubicPositions { table, side })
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
