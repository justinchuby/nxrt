use super::*;
use nxrt_mobius::models::grid_rotary_vision::GridRotaryLayout;

pub struct ImportedOvis25StandaloneVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 3],
    layout: GridRotaryLayout,
    position_side: usize,
    window_blocks: Option<NonZeroUsize>,
}

pub struct Ovis25StandaloneVisionInputs {
    pub taps: Ovis25PositionTaps,
    pub encoder: Ovis25VisionEncoderInputs,
}

impl ImportedOvis25StandaloneVision {
    /// Prepare block-ordered positions for packed images and videos and enforce both
    /// the dense attention and gathered position budgets.
    pub fn prepare_inputs(
        &self,
        pixel_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_position_elements: usize,
        max_attention_elements: usize,
    ) -> Result<Ovis25StandaloneVisionInputs> {
        ensure!(
            pixel_shape[1] == self.layout.patch_width,
            "standalone Ovis2.5 pixel_values need patch width {}, got {}",
            self.layout.patch_width,
            pixel_shape[1]
        );
        let hidden_shape = [pixel_shape[0], self.layout.hidden_width];
        positions::check_tap_budget(hidden_shape[0], hidden_shape[1], max_position_elements)?;
        let encoder_layout = GridRotaryLayout {
            patch_width: self.layout.hidden_width,
            ..self.layout
        };
        let encoder = encoder::prepare_inputs(
            encoder_layout,
            hidden_shape,
            grid_thw,
            max_attention_elements,
            self.window_blocks,
        )?;
        let mut taps = Ovis25PositionTaps::with_capacity(pixel_shape[0]);
        let mut offset = 0;
        // The encoder planner already validated grid volumes against the row count.
        for &[t, h, w] in grid_thw {
            let (t, h, w) = (t as usize, h as usize, w as usize);
            let end = offset + t * h * w;
            for &[y, x] in &encoder.position_yx[offset..end] {
                taps.push(self.position_side, [h, w], [y as usize, x as usize]);
            }
            offset = end;
        }
        Ok(Ovis25StandaloneVisionInputs { taps, encoder })
    }
}

/// Import a standalone Ovis2_5VisionModel from prepared
/// patches through post-normalized features, with one row per source patch.
pub fn import_ovis25_standalone_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25StandaloneVision> {
    ensure!(
        options.context_limit.is_none(),
        "standalone Ovis2.5 vision does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = StandaloneVision::parse(&bytes)?;
    let shape = cfg.patch_shape()?;
    let namespaces = encoder::standalone_namespaces(&cfg, options)?;
    let names = encoder::standalone_keys(&namespaces);
    let keys = STANDALONE_PATCH_KEYS
        .into_iter()
        .chain([positions::STANDALONE_POSITION_KEY])
        .chain(names.iter().map(String::as_str))
        .collect::<Vec<_>>();
    let source = open_component_weights(directory, "", &keys, admission.clone())?;
    let stem = bind_patch_projection(
        &source,
        STANDALONE_PATCH_NS,
        cfg.dtype()?,
        cfg.width(),
        shape,
    )?;
    let positions = positions::bind_standalone(&cfg, &source)?;
    let (encoder, mut layout, dtype) =
        encoder::bind_standalone_encoder(&cfg, &source, &namespaces)?;
    layout.patch_width = stem.patch_width();
    let graph = positions
        .build_frame_tower(&stem, &encoder, options.graph_limits)
        .context("compose the standalone Ovis2.5 patch, position, and frame encoder stages")?;
    let (graph, weights) = bind_graph("ovis25_standalone_vision", graph, &source, admission)?;
    Ok(ImportedOvis25StandaloneVision {
        graph,
        weights,
        dtype,
        patch_shape: shape,
        layout,
        position_side: positions.side,
        window_blocks: encoder::standalone_window_blocks(&cfg)?,
    })
}
