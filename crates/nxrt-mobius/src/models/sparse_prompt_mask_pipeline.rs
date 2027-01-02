//! Compose sparse prompts with the tracker mask decoder over prepared image maps.

use super::{
    dense_mask_prompts::{DenseMaskPrompts, image_positions},
    fourier_sparse_prompts::{FourierSparsePrompts, SparsePrompts},
    spatial_feature_pyramid::{PyramidLevel, forward_features},
    spatial_mask_override,
    spatial_memory_pointers::{SpatialPointerProjection, gate_pointer, squeeze_prompt},
    spatial_tracking_readout::{best_candidate, project_candidate},
    tiled_patch_transformer::TiledPatchTransformer,
    two_way_mask_decoder::{MaskSelection, TwoWayMaskDecoder},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub enum MaskPrompts<'a> {
    Sparse(Option<SparsePrompts>, &'a Parameter),
    Feedback(Option<SparsePrompts>, &'a DenseMaskPrompts),
}

impl MaskPrompts<'_> {
    fn embed(
        self,
        graph: &mut GraphBuilder,
        prompts: &FourierSparsePrompts,
        image: &Value,
    ) -> Result<[Value; 3]> {
        match self {
            Self::Sparse(mode, image_fourier) => {
                let [sparse, dense] = match mode {
                    Some(mode) => prompts.embed_inputs(graph, mode)?,
                    None => {
                        let mut op = graph.ops();
                        [
                            prompts.absent_points(&mut op, image)?,
                            prompts.absent_mask(&mut op, image)?,
                        ]
                    }
                };
                let positions =
                    image_positions(&mut graph.ops(), prompts.grid_side, image_fourier)?;
                Ok([sparse, dense, positions])
            }
            Self::Feedback(mode, masks) => {
                if masks.grid_side != prompts.grid_side {
                    return Err(MobiusError::InvalidArgument(
                        "tracker dense and sparse prompt grids must match".into(),
                    ));
                }
                let [dense, positions] = masks.embed_inputs(graph, true)?;
                let sparse = match mode {
                    Some(mode) => prompts.sparse_inputs(graph, mode)?,
                    None => prompts.absent_points(&mut graph.ops(), image)?,
                };
                Ok([sparse, dense, positions])
            }
        }
    }
}

pub fn build(
    prompts: &FourierSparsePrompts,
    mode: Option<SparsePrompts>,
    image_fourier: &Parameter,
    no_memory: Option<&Parameter>,
    decoder: &TwoWayMaskDecoder,
    selection: MaskSelection,
    limits: Limits,
) -> Result<Graph> {
    validate(prompts, decoder)?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("sparse_prompt_mask_pipeline");
    let [image, fine, middle] = prepared_image(&mut graph, prompts, decoder)?;
    let image = if let Some(bias) = no_memory {
        add_no_memory(&mut graph.ops(), &image, bias, prompts.width)?
    } else {
        image
    };
    let [sparse, dense, positions] =
        MaskPrompts::Sparse(mode, image_fourier).embed(&mut graph, prompts, &image)?;
    decoder.finish(
        graph,
        selection,
        [image, dense, positions, sparse, fine, middle],
    )
}

pub fn build_with_mask(
    prompts: &FourierSparsePrompts,
    mode: Option<SparsePrompts>,
    masks: &DenseMaskPrompts,
    decoder: &TwoWayMaskDecoder,
    selection: MaskSelection,
    limits: Limits,
) -> Result<Graph> {
    validate(prompts, decoder)?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("mask_prompt_pipeline");
    let [image, fine, middle] = prepared_image(&mut graph, prompts, decoder)?;
    let [sparse, dense, positions] =
        MaskPrompts::Feedback(mode, masks).embed(&mut graph, prompts, &image)?;
    decoder.finish(
        graph,
        selection,
        [image, dense, positions, sparse, fine, middle],
    )
}

/// Prepare an external prediction and derive its propagation pointer from
/// the best mask-only decoder token. Decoder masks are not predictions here.
pub fn build_external_mask(
    prompts: (&FourierSparsePrompts, &DenseMaskPrompts),
    decoder: &TwoWayMaskDecoder,
    projection: &SpatialPointerProjection,
    mask_override: (NonZeroUsize, NonZeroUsize, &[Parameter; 2]),
    limits: Limits,
) -> Result<Graph> {
    let (prompts, masks) = prompts;
    let (image_side, logits_side, downsample) = mask_override;
    validate(prompts, decoder)?;
    if masks.grid_side != prompts.grid_side
        || projection.projection.input.input_width() != prompts.width
    {
        return Err(MobiusError::InvalidArgument(
            "external mask pipeline requires matching prompt grids and decoder and pointer widths"
                .into(),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("external_mask_pointer_pipeline");
    let [image, _, _] = prepared_image(&mut graph, prompts, decoder)?;
    let input = spatial_mask_override::mask_input(&mut graph)?;
    let mut op = graph.ops();
    let [low, high, iou, score, mask] =
        spatial_mask_override::forward(&mut op, &input, image_side, logits_side, downsample)?;
    let [dense, positions] = masks.forward(&mut op, mask, true)?;
    let sparse = prompts.absent_points(&mut op, &image)?;
    let [candidate_scores, tokens, candidate_presence] =
        decoder.pointer_candidates(&mut graph, [&image, &dense, &positions, &sparse])?;
    let mut op = graph.ops();
    let best = best_candidate(&mut op, &candidate_scores)?;
    let candidate_presence = squeeze_prompt(&mut op, &candidate_presence)?;
    let pointer = project_candidate(&mut op, projection, &tokens, &best, &candidate_presence)?;
    let pointer = gate_pointer(&mut op, &pointer, &score, &projection.absent)?;
    graph.output("selected_mask_logits", &low)?;
    graph.output("high_res_mask_logits", &high)?;
    graph.output("iou_scores", &iou)?;
    graph.output("object_score_logits", &score)?;
    graph.output("object_pointer", &pointer)?;
    graph.finish()
}

fn prepared_image(
    graph: &mut GraphBuilder,
    prompts: &FourierSparsePrompts,
    decoder: &TwoWayMaskDecoder,
) -> Result<[Value; 3]> {
    let batch = graph.symbol("batch")?;
    let side = prompts.grid_side;
    let image = graph.input(
        "image_embeddings",
        DataType::Float32,
        vec![batch, prompts.width.into(), side.into(), side.into()],
    )?;
    let [fine, middle] = decoder.skip_inputs(graph, batch, Some(side))?;
    Ok([image, fine, middle])
}

pub fn build_from_pixels(
    vision: (&TiledPatchTransformer, &[PyramidLevel; 3]),
    no_memory: &Parameter,
    prompts: (&FourierSparsePrompts, MaskPrompts<'_>),
    decoder: &TwoWayMaskDecoder,
    selection: MaskSelection,
    limits: Limits,
) -> Result<Graph> {
    let (tower, levels) = vision;
    let (prompts, mode) = prompts;
    validate(prompts, decoder)?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name(match mode {
        MaskPrompts::Sparse(..) => "first_frame_sparse_mask_pipeline",
        MaskPrompts::Feedback(..) => "first_frame_mask_feedback_pipeline",
    });
    let [image, fine, middle] = encode_image(
        &mut graph,
        tower,
        levels,
        no_memory,
        prompts.width,
        prompts.grid_side,
    )?;
    let [sparse, dense, positions] = mode.embed(&mut graph, prompts, &image)?;
    decoder.finish(
        graph,
        selection,
        [image, dense, positions, sparse, fine, middle],
    )
}

/// Publish the same three maps consumed by the sparse and feedback decoders.
/// The coarse map already contains the first-frame no-memory embedding.
pub fn build_image_features(
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel; 3],
    no_memory: &Parameter,
    width: usize,
    grid_side: usize,
    limits: Limits,
) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("first_frame_image_features");
    let [image, fine, middle] =
        encode_image(&mut graph, tower, levels, no_memory, width, grid_side)?;
    graph.output("image_embeddings", &image)?;
    graph.output("high_res_features.0", &fine)?;
    graph.output("high_res_features.1", &middle)?;
    graph.finish()
}

fn encode_image(
    graph: &mut GraphBuilder,
    tower: &TiledPatchTransformer,
    levels: &[PyramidLevel; 3],
    no_memory: &Parameter,
    width: usize,
    grid_side: usize,
) -> Result<[Value; 3]> {
    let pixels = tower.input(graph)?;
    let mut op = graph.ops();
    let (_, features) = op.with_scope("vision", |op| {
        forward_features(op, tower, levels, width, &pixels)
    })?;
    let Ok([(fine, fine_side), (middle, middle_side), (image, side)]) =
        <[_; 3]>::try_from(features)
    else {
        return Err(MobiusError::InvalidArgument(
            "tracker vision must produce three feature maps".into(),
        ));
    };
    if side != grid_side
        || side.checked_mul(2) != Some(middle_side)
        || side.checked_mul(4) != Some(fine_side)
    {
        return Err(MobiusError::InvalidArgument(format!(
            "tracker vision sides {fine_side}, {middle_side}, {side} must match 4x, 2x, and 1x the prompt grid side {grid_side}"
        )));
    }
    let image = add_no_memory(&mut op, &image, no_memory, width)?;
    Ok([image, fine, middle])
}

fn add_no_memory(
    op: &mut crate::builder::OpBuilder<'_>,
    image: &Value,
    bias: &Parameter,
    width: usize,
) -> Result<Value> {
    let c = i64::try_from(width).map_err(|_| {
        MobiusError::InvalidArgument("tracker hidden width exceeds ONNX Int64".into())
    })?;
    let bias = read_parameter(op, bias, DataType::Float32)?;
    let bias = op.reshape_to(&bias, &[1, c, 1, 1])?;
    op.add(image, &bias)
}

fn validate(prompts: &FourierSparsePrompts, decoder: &TwoWayMaskDecoder) -> Result<()> {
    if prompts.width != decoder.transformer.width.get() || prompts.grid_side == 0 {
        return Err(MobiusError::InvalidArgument(
            "sparse prompt mask pipeline requires matching encoder and decoder widths and a nonempty image grid".into(),
        ));
    }
    Ok(())
}
