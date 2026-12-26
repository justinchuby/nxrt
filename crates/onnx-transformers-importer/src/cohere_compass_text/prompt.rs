use super::*;
use crate::Roles;
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_mobius::models::embedding::build_named_placeholder_embeddings;

pub struct ImportedCohereCompassPrompt {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    vocab: usize,
    spatial_merge: usize,
    image_token: i64,
    video_token: i64,
}

/// Index into the packed feature rows for one modality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompassVisualRow {
    Image(usize),
    Video(usize),
}

pub struct CohereCompassPromptInputs {
    /// Temporal, height, and width rows for `[3, 1, tokens]`.
    pub position_ids: [Vec<i64>; 3],
    pub visual_pos_mask: Vec<bool>,
    /// Use this order to combine corresponding image and video DeepStack streams.
    pub visual_rows: Vec<CompassVisualRow>,
    /// First scalar coordinate for the text continuation, repeated across all axes.
    pub next_position: i64,
}

impl ImportedCohereCompassPrompt {
    /// Plan one unpadded prompt. Supply one image grid per image placeholder
    /// run and one `[1,h,w]` grid per timestamp-separated video frame run.
    pub fn prepare_inputs(
        &self,
        input_ids: &[i64],
        image_grids: &[[usize; 3]],
        video_frames: &[[usize; 3]],
    ) -> Result<CohereCompassPromptInputs> {
        plan(
            input_ids,
            image_grids,
            video_frames,
            self.vocab,
            self.spatial_merge,
            self.image_token,
            self.video_token,
        )
    }
}

fn plan(
    ids: &[i64],
    images: &[[usize; 3]],
    videos: &[[usize; 3]],
    vocab: usize,
    merge: usize,
    image_token: i64,
    video_token: i64,
) -> Result<CohereCompassPromptInputs> {
    ensure!(
        !ids.is_empty()
            && i64::try_from(ids.len()).is_ok()
            && ids
                .iter()
                .all(|&id| usize::try_from(id).is_ok_and(|id| id < vocab)),
        "Compass needs a nonempty unpadded prompt of valid text vocabulary IDs; check the processor tokens"
    );
    let mut position_ids = std::array::from_fn(|_| Vec::with_capacity(ids.len()));
    let mut visual_pos_mask = Vec::with_capacity(ids.len());
    let mut visual_rows = Vec::new();
    let mut position = 0i64;
    let mut image_grids = images.iter();
    let mut video_grids = videos.iter();
    let mut image_rows = 0;
    let mut video_rows = 0;
    for run in ids.chunk_by(|a, b| a == b) {
        let id = run[0];
        let is_image = id == image_token;
        if !is_image && id != video_token {
            let end = position
                .checked_add(run.len() as i64)
                .context("Compass prompt positions overflow; shorten the prompt")?;
            for axis in &mut position_ids {
                axis.extend(position..end);
            }
            visual_pos_mask.extend(std::iter::repeat_n(false, run.len()));
            position = end;
            continue;
        }
        let (grid, rows, modality) = if is_image {
            (image_grids.next(), &mut image_rows, "image")
        } else {
            (video_grids.next(), &mut video_rows, "video frame")
        };
        let &[t,h,w] = grid.with_context(|| format!("missing Compass {modality} grid for placeholder run; supply the matching processor grid"))?;
        ensure!(
            t > 0
                && (is_image || t == 1)
                && h > 0
                && w > 0
                && h.is_multiple_of(merge)
                && w.is_multiple_of(merge),
            "Compass {modality} grid [{t},{h},{w}] needs positive dimensions, spatial multiples of {merge}, and one temporal plane per video run"
        );
        let (h, w) = (h / merge, w / merge);
        ensure!(
            t.checked_mul(h).and_then(|n| n.checked_mul(w)) == Some(run.len()),
            "Compass {modality} grid [{t},{h},{w}] after merging does not match {} placeholder tokens; restore the matching processor prompt",
            run.len()
        );
        let extent = t.max(h).max(w) as i64;
        let end = position
            .checked_add(extent)
            .context("Compass vision coordinates overflow; shorten the prompt")?;
        for time in 0..t {
            for y in 0..h {
                for x in 0..w {
                    for (axis, offset) in position_ids.iter_mut().zip([time, y, x]) {
                        axis.push(position + offset as i64);
                    }
                    visual_pos_mask.push(true);
                    visual_rows.push(if is_image {
                        CompassVisualRow::Image(*rows)
                    } else {
                        CompassVisualRow::Video(*rows)
                    });
                    *rows += 1;
                }
            }
        }
        position = end;
    }
    ensure!(
        image_grids.next().is_none() && video_grids.next().is_none(),
        "unused Compass image or video frame grid; pass exactly the grids represented in the prompt"
    );
    Ok(CohereCompassPromptInputs {
        position_ids,
        visual_pos_mask,
        visual_rows,
        next_position: position,
    })
}

/// Bind the parent's original text embedding table. Feed `input_ids` and
/// packed `image_features` and `video_features` in checkpoint precision.
/// An absent modality takes zero rows. The graph returns `inputs_embeds`.
pub fn import_cohere_compass_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCohereCompassPrompt> {
    ensure!(
        options.context_limit.is_none(),
        "Compass prompt assembly does not use a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "cohere_compass",
        "Compass prompt assembly needs the original cohere_compass multimodal parent"
    );
    let parent = read_parent(&bytes)?;
    let text = Text::read(parent.text_config)?;
    let vocab = text.config.vocab_size;
    let width = text.config.hidden_size;
    let spatial_merge = parent
        .vision_config
        .and_then(|vision| vision.spatial_merge_size)
        .context("Compass prompt assembly needs the original vision_config.spatial_merge_size")?
        .get();
    let image_token = parent.image_token_id.unwrap_or(255031);
    let video_token = parent.video_token_id.unwrap_or(255032);
    ensure!(
        image_token != video_token
            && [image_token, video_token]
                .into_iter()
                .all(|id| usize::try_from(id).is_ok_and(|id| id < vocab)),
        "Compass image_token_id and video_token_id must be distinct and inside the text vocabulary; restore the original marker IDs"
    );
    let dtype = text.config.declared_dtype()?.or(declared_dtype(
        parent.dtype.as_deref(),
        parent.torch_dtype.as_deref(),
    )?);
    let source = crate::vision::open_component_weights(
        directory,
        "model.language_model.embed_tokens.",
        &["model.language_model.embed_tokens.weight"],
        admission.clone(),
    )?;
    let mut roles = Roles::in_namespace(&source, NAMESPACE, "embed_tokens.weight", dtype)?;
    let dtype = roles.dtype;
    let table = roles.take_parameter("embed_tokens.weight", &[vocab, width])?;
    ensure!(
        !roles
            .source
            .keys()
            .any(|key| key.starts_with("embed_tokens.")),
        "unexpected Compass token embedding tensor; restore the original embed_tokens.weight"
    );
    let graph = build_named_placeholder_embeddings(
        table,
        &[
            ("image_features", "image_rows", image_token, dtype),
            ("video_features", "video_rows", video_token, dtype),
        ],
        options.graph_limits,
    )
    .context("build the Compass image/video prompt embedding assembly")?;
    let (artifact, weights) = bind_component("cohere_compass_prompt", graph, &source, admission)?;
    Ok(ImportedCohereCompassPrompt {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        vocab,
        spatial_merge,
        image_token,
        video_token,
    })
}
