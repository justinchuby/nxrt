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
    let mut indicator_ids = ids.clone();
    for &(marker, row) in indicators {
        let m = op.onnx("Equal", &[(&ids).into(), Input::I64(marker)], &[])?;
        indicator_ids = op.onnx(
            "Where",
            &[(&m).into(), Input::I64(row), (&indicator_ids).into()],
            &[],
        )?;
    }
    // Unmapped prompt values are unchanged; a mapped negative marker always becomes nonnegative.
    let changed = op.onnx("Equal", &[(&indicator_ids).into(), (&ids).into()], &[])?;
    let changed = op.unary("Not", &changed)?;
    let locations = mask_indices(op, &changed)?;
    let index = op.onnx(
        "GatherND",
        &[(&indicator_ids).into(), (&locations).into()],
        &[],
    )?;
    let rows = nn::read_parameter_rows(op, visual, &index, text_dtype)?;
    let output = replace_indexed_rows(op, text, &locations, &rows)?;
    graph.output("inputs_embeds", &output)?;
    graph.finish()
}
