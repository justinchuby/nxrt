//! Structural application bindings. Driver availability is resolved separately.
use super::{assets::decode, check::error, *};
use crate::{
    MetadataError,
    schema::{DecisionSetSpec, TokenizerFacts},
};
use std::collections::BTreeSet;

pub(super) const TOOLS: &str = "pkg.nxrt.chat.tools@1";
pub(super) const DECISION: &str = "pkg.nxrt.decision@4";

#[derive(Deserialize)]
struct Tools {
    protocol: String,
    prompt: String,
    reply: String,
    tokenizer: String,
}

fn entry<'a>(
    doc: &'a Document,
    view: &Interface,
    field: &str,
) -> Result<&'a Program, MetadataError> {
    view.program
        .as_ref()
        .and_then(|key| doc.programs.get(key))
        .ok_or_else(|| error(format!("{field}: bind a single declared program")))
}

pub(super) fn tools(
    doc: &Document,
    view: &Interface,
    params: &Parameters,
    field: &str,
) -> Result<String, MetadataError> {
    let program = entry(doc, view, field)?;
    let t: Tools = decode(params, field)?;
    if !matches!(t.protocol.split_once('@'), Some((name,rev)) if !name.is_empty() && !rev.is_empty() && !rev.contains('@'))
    {
        return Err(error(format!(
            "{field}.protocol: supply an exact name@revision pair"
        )));
    }
    if !program
        .inputs
        .get(&t.prompt)
        .is_some_and(|p| matches!(p.dtype, Dtype::Int32 | Dtype::Int64))
    {
        return Err(error(format!(
            "{field}.prompt: bind {:?} to a public integer token input",
            t.prompt
        )));
    }
    if !program
        .outputs
        .get(&t.reply)
        .is_some_and(|p| matches!(p.dtype, Dtype::Int32 | Dtype::Int64))
    {
        return Err(error(format!(
            "{field}.reply: bind {:?} to a public integer token output",
            t.reply
        )));
    }
    Ok(t.tokenizer)
}

#[derive(Deserialize)]
struct Decision {
    tokens: String,
    tokenizer: TokenizerFacts,
    set: DecisionSetSpec,
    results: Results,
    max_options: std::num::NonZeroUsize,
}
#[derive(Deserialize)]
struct Results {
    probabilities: String,
    label_logits: String,
    prompt_tokens: String,
}

pub(super) fn decision(
    doc: &Document,
    view: &Interface,
    params: &Parameters,
    field: &str,
) -> Result<TokenizerFacts, MetadataError> {
    let program = entry(doc, view, field)?;
    let d: Decision = decode(params, field)?;
    let inputs = &d.set.inputs;
    let mut seen = BTreeSet::from([d.tokens.as_str()]);
    for name in inputs.names() {
        if !seen.insert(name) {
            return Err(error(format!(
                "{field}.set.inputs: duplicate target {name:?}, bind distinct structural ports"
            )));
        }
    }
    if d.set.labels.len() != d.max_options.get() || d.set.labels.iter().any(String::is_empty) {
        return Err(error(format!(
            "{field}.set.labels: supply one nonempty label per admitted option"
        )));
    }
    let width = d
        .tokenizer
        .vocab_size
        .filter(|&n| n > 0 && !d.tokenizer.artifacts.is_empty())
        .ok_or_else(|| {
            error(format!(
                "{field}.tokenizer: supply a positive vocabulary size and local artifacts"
            ))
        })?;
    let input = |name: &str, dtype, rank| {
        program
            .inputs
            .get(name)
            .filter(|p| p.dtype == dtype && p.shape.len() == rank)
            .map(|p| p.shape.as_slice())
            .ok_or_else(|| {
                error(format!(
                    "{field}: bind {name:?} to a public {dtype:?} input of rank {rank}"
                ))
            })
    };
    use Dim::Fixed;
    use Dtype::{Float32, Int64};
    let tokens = input(&d.tokens, Int64, 2)?;
    let sequence = tokens[1].clone();
    let questions = input(&inputs.answer_positions, Int64, 1)?[0].clone();
    let labels = input(&inputs.label_ids, Int64, 2)?;
    let offered = labels[0].clone();
    if tokens[0] != Fixed(1)
        || input(&inputs.token_spans, Int64, 2)? != [sequence.clone(), Fixed(4)]
        || input(&inputs.attention_bias, Float32, 4)?
            != [Fixed(1), Fixed(1), sequence.clone(), sequence]
        || input(&inputs.label_mask, Int64, 2)? != labels
        || input(&inputs.label_questions, Int64, 1)? != &labels[..1]
    {
        return Err(error(format!(
            "{field}.set.inputs: align token spans, attention, labels, mask and question axes with the declared set"
        )));
    }
    for (name, dtype, shape) in [
        (d.results.probabilities, Float32, vec![offered]),
        (
            d.results.label_logits,
            Float32,
            vec![questions, Fixed(width as u64)],
        ),
        (d.results.prompt_tokens, Int64, vec![]),
    ] {
        if !program.outputs.get(&name).is_some_and(|p| {
            p.dtype == dtype && p.shape == shape && !p.optional && p.family == Family::Materialized
        }) {
            return Err(error(format!(
                "{field}.results: bind {name:?} to a required materialized {dtype:?} output with shape {shape:?}"
            )));
        }
    }
    Ok(d.tokenizer)
}
