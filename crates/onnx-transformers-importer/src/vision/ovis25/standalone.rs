use super::*;
use nxrt_mobius::models::grid_rotary_vision::GridRotaryLayout;

const PUBLISHED_PREFIX: &str = "visual_tokenizer.vit.vision_model.";

#[derive(Deserialize)]
struct PublishedParent {
    architectures: Option<Vec<String>>,
    vision_config: serde_json::Value,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    text_config: Option<PublishedText>,
}

#[derive(Deserialize)]
struct PublishedText {
    hidden_size: NonZeroUsize,
}

pub(super) fn read_published_vision(bytes: &[u8]) -> Result<(StandaloneVision, Option<DataType>)> {
    let (vision, declared, _) = read_published_parent(bytes)?;
    Ok((vision, declared))
}

fn read_published_parent(
    bytes: &[u8],
) -> Result<(StandaloneVision, Option<DataType>, Option<PublishedText>)> {
    ensure!(
        checkpoint_identity(bytes)?.model_type == "ovis2_5",
        "Transformers Ovis2.5 vision requires an ovis2_5 parent with vision_config"
    );
    let parent: PublishedParent = serde_json::from_slice(bytes)
        .context("read the published Transformers Ovis2.5 parent vision_config")?;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["Ovis2_5ForConditionalGeneration"] || a == ["Ovis2_5Model"]),
        "Transformers Ovis2.5 vision requires the original Ovis2_5 model or generation class, got {:?}",
        parent.architectures
    );
    let mut cfg = StandaloneVision::parse(&serde_json::to_vec(&parent.vision_config)?)?;
    if let Some(rope) = &mut cfg.rope_parameters
        && rope.rope_type == "default"
    {
        // The published vision config predates the axial label.
        rope.rope_type = "axial".into();
    }
    let declared = cfg.dtype()?.or(declared_dtype(
        parent.dtype.as_deref(),
        parent.torch_dtype.as_deref(),
    )?);
    Ok((cfg, declared, parent.text_config))
}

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

/// Metadata shared by every independent frame invocation of one sampled clip.
pub struct Ovis25FramewiseVideoInputs {
    /// Grid of the complete clip, for text prompt assembly.
    pub clip_grid: [i64; 3],
    /// Shape of one contiguous frame's patch rows.
    pub frame_patch_shape: [usize; 2],
    pub frame: Ovis25StandaloneVisionInputs,
}

impl ImportedOvis25StandaloneVision {
    /// Validate a frame-major clip and prepare a reusable single-frame plan.
    /// The budgets apply to one invocation, not the complete clip. Concatenate
    /// projected rows in sampled frame order before binding the video prompt.
    pub fn prepare_video_frames(
        &self,
        profile: &super::ImportedOvis25VideoPreprocessing,
        pixel_shape: [usize; 2],
        frame_grids: &[[i64; 3]],
        max_position_elements: usize,
        max_attention_elements: usize,
    ) -> Result<Ovis25FramewiseVideoInputs> {
        let clip_grid = profile.clip_grid(frame_grids)?;
        let frames = frame_grids.len();
        ensure!(
            pixel_shape[0].is_multiple_of(frames),
            "Ovis2.5 clip has {} patch rows across {frames} frames; supply the contiguous frame-major processor output",
            pixel_shape[0]
        );
        let frame_patch_shape = [pixel_shape[0] / frames, pixel_shape[1]];
        let frame = self.prepare_inputs(
            frame_patch_shape,
            &frame_grids[..1],
            max_position_elements,
            max_attention_elements,
        )?;
        Ok(Ovis25FramewiseVideoInputs {
            clip_grid,
            frame_patch_shape,
            frame,
        })
    }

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
    import_vision(directory, admission, options, VisionOutput::Standalone)
}

/// Import only the vision tower from a published Transformers Ovis2.5 parent.
/// Bind the original publisher's tensor names without loading the language model.
pub fn import_ovis25_transformers_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25StandaloneVision> {
    import_vision(directory, admission, options, VisionOutput::Published)
}

/// Import published Ovis2.5 vision features and soft visual tokens.
/// The tokenizer consumes pre-norm patch rows inside the graph.
pub fn import_ovis25_transformers_vision_tokens_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25StandaloneVision> {
    import_vision(directory, admission, options, VisionOutput::PublishedTokens)
}

/// Import published Ovis2.5 patch features, visual tokens, and language-width
/// visual embeddings. Text weights and generation are not part of the graph.
pub fn import_ovis25_transformers_vision_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25StandaloneVision> {
    import_vision(
        directory,
        admission,
        options,
        VisionOutput::PublishedEmbeddings,
    )
}

enum VisionOutput {
    Standalone,
    Published,
    PublishedTokens,
    PublishedEmbeddings,
}

fn import_vision(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    output: VisionOutput,
) -> Result<ImportedOvis25StandaloneVision> {
    ensure!(
        options.context_limit.is_none(),
        "standalone Ovis2.5 vision does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let parent = !matches!(output, VisionOutput::Standalone);
    let (cfg, prefix, declared, text) = if parent {
        let (cfg, declared, text) = read_published_parent(&bytes)?;
        (cfg, PUBLISHED_PREFIX, declared, text)
    } else {
        let cfg = StandaloneVision::parse(&bytes)?;
        let declared = cfg.dtype()?;
        (cfg, "", declared, None)
    };
    let shape = cfg.patch_shape()?;
    let mut namespaces = encoder::standalone_namespaces(&cfg, options)?;
    let layer_prefix = if parent {
        format!("{prefix}encoder.layers.")
    } else {
        "layers.".into()
    };
    if parent {
        for namespace in &mut namespaces {
            *namespace = format!("{prefix}encoder.{namespace}");
        }
    }
    let norm = format!("{prefix}post_layernorm.");
    let names = encoder::standalone_keys(&namespaces, &norm);
    let patch_namespace = format!("{prefix}{STANDALONE_PATCH_NS}");
    let position_namespace = format!("{prefix}embeddings.position_embedding.");
    let mut weights = STANDALONE_PATCH_KEYS
        .into_iter()
        .chain([positions::STANDALONE_POSITION_KEY])
        .map(|key| format!("{prefix}{key}"))
        .chain(names)
        .collect::<Vec<_>>();
    let tokenizer = matches!(
        output,
        VisionOutput::PublishedTokens | VisionOutput::PublishedEmbeddings
    )
    .then(|| tokenizer::TokenizerGeometry::published(&cfg))
    .transpose()?;
    if tokenizer.is_some() {
        weights.extend(tokenizer::KEYS.map(str::to_owned));
    }
    let language_width = if matches!(output, VisionOutput::PublishedEmbeddings) {
        weights.push(embedding::VISUAL_TABLE.into());
        Some(
            text.context("published Ovis2.5 visual embeddings require text_config.hidden_size")?
                .hidden_size
                .get(),
        )
    } else {
        None
    };
    let keys = weights.iter().map(String::as_str).collect::<Vec<_>>();
    let source = open_component_weights(
        directory,
        if tokenizer.is_some() {
            "visual_tokenizer."
        } else {
            prefix
        },
        &keys,
        admission.clone(),
    )?;
    let stem = bind_patch_projection(&source, &patch_namespace, declared, cfg.width(), shape)?;
    let positions = positions::bind_standalone(&cfg, &source, &position_namespace, declared)?;
    let (encoder, mut layout, dtype) = encoder::bind_standalone_encoder(
        &cfg,
        &source,
        &namespaces,
        &layer_prefix,
        &norm,
        declared,
    )?;
    layout.patch_width = stem.patch_width();
    let tokenizer = tokenizer
        .map(|head| head.bind_declared(&source, declared))
        .transpose()?;
    let table = language_width
        .map(|width| {
            embedding::bind_visual_rows(
                &source,
                declared,
                cfg.vocab_size.map_or(65536, NonZeroUsize::get),
                width,
            )
        })
        .transpose()?;
    let graph = positions
        .build_frame_tower(
            &stem,
            &encoder,
            tokenizer.as_ref(),
            table.as_ref(),
            options.graph_limits,
        )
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
