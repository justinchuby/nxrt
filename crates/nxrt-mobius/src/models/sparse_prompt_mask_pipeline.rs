//! Compose sparse prompts with the tracker mask decoder over prepared image maps.

use super::{
    dense_mask_prompts::image_positions,
    fourier_sparse_prompts::{FourierSparsePrompts, SparsePrompts},
    two_way_mask_decoder::{MaskSelection, TwoWayMaskDecoder},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Parameter},
};
use nxrt_ir::{DataType, Graph};

pub fn build(
    prompts: &FourierSparsePrompts,
    mode: SparsePrompts,
    image_fourier: &Parameter,
    decoder: &TwoWayMaskDecoder,
    selection: MaskSelection,
    limits: Limits,
) -> Result<Graph> {
    if prompts.width != decoder.transformer.width.get() || prompts.grid_side == 0 {
        return Err(MobiusError::InvalidArgument(
            "sparse prompt mask pipeline requires matching encoder and decoder widths and a nonempty image grid".into(),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("sparse_prompt_mask_pipeline");
    let batch = graph.symbol("batch")?;
    let side = prompts.grid_side;
    let image = graph.input(
        "image_embeddings",
        DataType::Float32,
        vec![batch, prompts.width.into(), side.into(), side.into()],
    )?;
    let [fine, middle] = decoder.skip_inputs(&mut graph, batch, Some(side))?;
    let [sparse, dense] = prompts.embed_inputs(&mut graph, mode)?;
    let positions = image_positions(&mut graph.ops(), side, image_fourier)?;
    decoder.finish(
        graph,
        selection,
        [image, dense, positions, sparse, fine, middle],
    )
}
