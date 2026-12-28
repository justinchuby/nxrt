//! Assemble text prompts from soft visual tokens and discrete vocabulary markers.

use super::{
    TokenEmbedding, mask_indices, project_probabilities, replace_indexed_rows, replace_token_rows,
    vocabulary_geometry,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    nn,
};
use nxrt_ir::{DataType, Graph};
use std::collections::BTreeSet;

/// Insert soft visual atoms and gather indicator rows directly from the visual vocabulary.
/// Atom distributions follow batch-major prompt order.
pub fn build_visual_token_prompt(
    text: Parameter,
    visual: &Parameter,
    atom_marker: i64,
    indicators: &[(i64, i64)],
    limits: Limits,
) -> Result<Graph> {
    let (vocab, width, dtype) = vocabulary_geometry(visual)?;
    let (_, text_width, text_dtype) = vocabulary_geometry(&text)?;
    let mut seen = BTreeSet::from([atom_marker]);
    if atom_marker >= 0
        || indicators.is_empty()
        || text_width != width
        || indicators.iter().any(|&(marker, row)| {
            marker >= 0
                || !seen.insert(marker)
                || !usize::try_from(row).is_ok_and(|row| row < vocab)
        })
    {
        return Err(MobiusError::InvalidArgument(
            "visual prompt requires matching embedding widths, distinct negative markers and valid indicator vocabulary indices".into(),
        ));
    }
    let lookup = TokenEmbedding::new(text)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let tokens = graph.symbol("tokens")?;
    let atoms = graph.symbol("visual_atoms")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let probabilities = graph.input("visual_tokens", dtype, vec![atoms, vocab.into()])?;
    let op = &mut graph.ops();
    let safe_ids = op.onnx("Max", &[(&ids).into(), Input::I64(0)], &[])?;
    let text = lookup.forward(op, safe_ids)?;
    let projected = project_probabilities(op, visual, &probabilities, dtype)?;
    let projected = op.cast(&projected, text_dtype)?;
    let text = replace_token_rows(op, &ids, text, atom_marker, &projected)?;
    let output = replace_indicators(op, &ids, text, visual, indicators, text_dtype)?;
    graph.output("inputs_embeds", &output)?;
    graph.finish()
}

/// Insert independent projected image and video rows, then replace boundary
/// IDs with their original visual-vocabulary indicator rows.
pub fn build_projected_visual_prompt(
    text: Parameter,
    visual: &Parameter,
    atoms: [i64; 2],
    indicators: &[(i64, i64)],
    limits: Limits,
) -> Result<Graph> {
    let (visual_vocab, width, dtype) = vocabulary_geometry(visual)?;
    let (text_vocab, text_width, text_dtype) = vocabulary_geometry(&text)?;
    let mut seen = BTreeSet::new();
    if text_width != width
        || indicators.is_empty()
        || atoms
            .into_iter()
            .chain(indicators.iter().map(|&(id, _)| id))
            .any(|id| !usize::try_from(id).is_ok_and(|id| id < text_vocab) || !seen.insert(id))
        || indicators
            .iter()
            .any(|&(_, row)| !usize::try_from(row).is_ok_and(|row| row < visual_vocab))
    {
        return Err(MobiusError::InvalidArgument(
            "projected visual prompt requires matching embedding widths, distinct in-vocabulary markers and valid indicator rows".into(),
        ));
    }
    let lookup = TokenEmbedding::new(text)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let tokens = graph.symbol("tokens")?;
    let image_rows = graph.symbol("image_rows")?;
    let video_rows = graph.symbol("video_rows")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let images = graph.input("image_features", dtype, vec![image_rows, width.into()])?;
    let videos = graph.input("video_features", dtype, vec![video_rows, width.into()])?;
    let op = &mut graph.ops();
    let text = lookup.forward(op, ids.clone())?;
    let images = op.cast(&images, text_dtype)?;
    let videos = op.cast(&videos, text_dtype)?;
    let text = replace_token_rows(op, &ids, text, atoms[0], &images)?;
    let text = replace_token_rows(op, &ids, text, atoms[1], &videos)?;
    let output = replace_indicators(op, &ids, text, visual, indicators, text_dtype)?;
    graph.output("inputs_embeds", &output)?;
    graph.finish()
}

fn replace_indicators(
    op: &mut crate::builder::OpBuilder<'_>,
    ids: &crate::builder::Value,
    text: crate::builder::Value,
    visual: &Parameter,
    indicators: &[(i64, i64)],
    text_dtype: DataType,
) -> Result<crate::builder::Value> {
    let mut changed: Option<crate::builder::Value> = None;
    let mut indicator_ids = ids.clone();
    for &(marker, row) in indicators {
        let m = op.onnx("Equal", &[ids.into(), Input::I64(marker)], &[])?;
        indicator_ids = op.onnx(
            "Where",
            &[(&m).into(), Input::I64(row), (&indicator_ids).into()],
            &[],
        )?;
        changed = Some(match changed {
            Some(previous) => op.onnx("Or", &[(&previous).into(), (&m).into()], &[])?,
            None => m,
        });
    }
    let changed = changed.ok_or_else(|| {
        MobiusError::InvalidArgument("visual prompt requires at least one indicator mapping".into())
    })?;
    let locations = mask_indices(op, &changed)?;
    let index = op.onnx(
        "GatherND",
        &[(&indicator_ids).into(), (&locations).into()],
        &[],
    )?;
    let rows = nn::read_parameter_rows(op, visual, &index, text_dtype)?;
    replace_indexed_rows(op, text, &locations, &rows)
}
