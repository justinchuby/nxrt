//! Compose sparse prompts with the tracker mask decoder over prepared image maps.

use super::{
    dense_mask_prompts::{DenseMaskPrompts, image_positions},
    fourier_sparse_prompts::{FourierSparsePrompts, SparsePrompts},
    spatial_feature_pyramid::{PyramidLevel, forward_features},
    tiled_patch_transformer::TiledPatchTransformer,
    two_way_mask_decoder::{MaskSelection, TwoWayMaskDecoder},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{DataType, Graph};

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
    let pixels = tower.input(&mut graph)?;
    let mut op = graph.ops();
    let (_, features) = op.with_scope("vision", |op| {
        forward_features(op, tower, levels, prompts.width, &pixels)
    })?;
    let Ok([(fine, fine_side), (middle, middle_side), (image, side)]) =
        <[_; 3]>::try_from(features)
    else {
        return Err(MobiusError::InvalidArgument(
            "tracker vision must produce three feature maps".into(),
        ));
    };
    if side != prompts.grid_side
        || side.checked_mul(2) != Some(middle_side)
        || side.checked_mul(4) != Some(fine_side)
    {
        return Err(MobiusError::InvalidArgument(format!(
            "tracker vision sides {fine_side}, {middle_side}, {side} must match 4x, 2x, and 1x the prompt grid side {}",
            prompts.grid_side
        )));
    }
    let image = add_no_memory(&mut op, &image, no_memory, prompts.width)?;
    let [sparse, dense, positions] = mode.embed(&mut graph, prompts, &image)?;
    decoder.finish(
        graph,
        selection,
        [image, dense, positions, sparse, fine, middle],
    )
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
