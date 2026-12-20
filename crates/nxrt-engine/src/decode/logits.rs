//! Extraction of next-token logits and hidden states from decode outputs.
//!
//! Pure code motion from `decode.rs`.

use super::*;

/// Locate the logits output selected by the resolved I/O contract.
fn logits_output_index(session: &Session, logits_output: Option<&str>) -> anyhow::Result<usize> {
    let declared = logits_output.context(
        "decoder logits role is unresolved; declare logits_output by giving the port the logits role in pipeline.workflow.components.<component>.ports.roles",
    )?;
    session
        .output_names()
        .iter()
        .position(|name| name == declared)
        .with_context(|| format!("declared logits output '{declared}' is not exposed by the graph"))
}

pub(crate) fn extract_next_token_logits_from_outputs(
    session: &Session,
    outputs: &[Value],
    logits_output: Option<&str>,
) -> anyhow::Result<Vec<f32>> {
    let logits_index = logits_output_index(session, logits_output)?;
    let logits = outputs
        .get(logits_index)
        .context("logits output index was out of range")?;
    let shape = logits.shape();
    let data = logits
        .to_vec_f32_lossy()
        .map_err(|e| anyhow::anyhow!("Failed to read logits tensor: {e}"))?;

    match shape {
        [vocab] if *vocab > 0 => Ok(data),
        [seq, vocab] if *seq > 0 && *vocab > 0 => {
            let vocab = *vocab as usize;
            let start = (*seq as usize - 1) * vocab;
            Ok(data[start..start + vocab].to_vec())
        }

        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => {
            let vocab = *vocab as usize;
            let start = (*seq as usize - 1) * vocab;
            Ok(data[start..start + vocab].to_vec())
        }
        other => anyhow::bail!("unsupported logits tensor shape: {other:?}"),
    }
}

pub(super) fn extract_logits_value_next(logits: &Value) -> anyhow::Result<Vec<f32>> {
    let sequence = extract_logits_value_sequence(logits)?;
    sequence
        .into_iter()
        .last()
        .context("logits tensor did not contain any sequence rows")
}

pub(super) fn extract_logits_value_sequence(logits: &Value) -> anyhow::Result<Vec<Vec<f32>>> {
    let shape = logits.shape();
    let data = logits
        .to_vec_f32_lossy()
        .map_err(|e| anyhow::anyhow!("Failed to read logits tensor: {e}"))?;

    match shape {
        [vocab] if *vocab > 0 => Ok(vec![data]),
        [seq, vocab] if *seq > 0 && *vocab > 0 => {
            let vocab = *vocab as usize;
            Ok(data
                .chunks(vocab)
                .take(*seq as usize)
                .map(|chunk| chunk.to_vec())
                .collect())
        }
        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => {
            let vocab = *vocab as usize;
            Ok(data
                .chunks(vocab)
                .take(*seq as usize)
                .map(|chunk| chunk.to_vec())
                .collect())
        }
        other => anyhow::bail!("unsupported logits tensor shape: {other:?}"),
    }
}
