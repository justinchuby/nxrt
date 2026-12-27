use super::*;
use nxrt_mobius::models::{
    grid_rotary_vision::GridRotaryLayout, soft_patch_vision::SoftPatchVision,
};

pub struct ImportedOvis25Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 3],
    patch_width: usize,
    layout: GridRotaryLayout,
}

pub struct Ovis25VisionInputs {
    pub positions: Ovis25PositionInputs,
    pub encoder: Ovis25VisionEncoderInputs,
}

impl ImportedOvis25Vision {
    /// Derive both inputs from one prepared image or video grid.
    pub fn prepare_inputs(
        &self,
        pixel_shape: [usize; 2],
        grid_thw: [usize; 3],
        max_position_elements: usize,
        max_attention_elements: usize,
    ) -> Result<Ovis25VisionInputs> {
        ensure!(
            pixel_shape[1] == self.patch_width,
            "Ovis2.5 needs flattened pixel_values width {}, got {:?}; supply complete channel/height/width patches",
            self.patch_width,
            pixel_shape
        );
        let grid = grid_thw.map(i64::try_from);
        let [Ok(t), Ok(h), Ok(w)] = grid else {
            anyhow::bail!("Ovis2.5 grid extents must fit Int64; split the input");
        };
        let hidden_shape = [pixel_shape[0], self.layout.hidden_width];
        let encoder = encoder::prepare_inputs(
            self.layout,
            hidden_shape,
            &[[t, h, w]],
            max_attention_elements,
            None,
        )?;
        let positions = positions::prepare_inputs(
            hidden_shape,
            grid_thw,
            self.layout.hidden_width,
            self.layout.spatial_merge,
            max_position_elements,
        )?;
        Ok(Ovis25VisionInputs { positions, encoder })
    }
}

/// Import prepared-patch Ovis2.5 vision from one image/video grid through soft visual tokens.
pub fn import_ovis25_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25Vision> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 vision does not use a text context_limit; omit it"
    );
    let cfg = Parent::read(directory)?;
    let depth = encoder::checked_depth(&cfg, options)?;
    let tokenizer = tokenizer::TokenizerGeometry::read(&cfg)?;
    let block_keys = (0..depth).flat_map(block::block_keys).collect::<Vec<_>>();
    let keys = KEYS
        .into_iter()
        .chain([positions::KEY])
        .chain(encoder::POST_KEYS)
        .chain(tokenizer::KEYS)
        .chain(block_keys.iter().map(String::as_str))
        .collect::<Vec<_>>();
    let source = open_component_weights(directory, "visual_tokenizer.", &keys, admission.clone())?;
    ensure!(
        source
            .tensors()
            .filter(|(key, _)| key.starts_with("visual_tokenizer."))
            .count()
            == keys.len(),
        "Ovis2.5 checkpoint does not contain exactly the expected visual_tokenizer tensors; restore the original published checkpoint"
    );
    let (stem, patch_shape) = bind_stem(&cfg, &source)?;
    let patch_width = stem.patch_width();
    let positions = positions::bind_positions(&cfg, &source)?;
    let (encoder, layout, dtype) = encoder::bind_encoder(&cfg, &source, depth)?;
    let tokenizer = tokenizer.bind(&cfg, &source)?;
    let graph = SoftPatchVision {
        stem,
        positions,
        encoder,
        tokenizer,
    }
    .build(options.graph_limits)
    .context("build the Ovis2.5 prepared-patch visual tokenizer graph")?;
    let (graph, weights) = bind_graph("ovis25_vision", graph, &source, admission)?;
    Ok(ImportedOvis25Vision {
        graph,
        weights,
        dtype,
        patch_shape,
        patch_width,
        layout,
    })
}
