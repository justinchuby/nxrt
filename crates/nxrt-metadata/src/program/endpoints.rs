//! Structural application bindings. Driver availability is resolved separately.
use super::{assets::decode, check::error, *};
use crate::{
    MetadataError,
    schema::{DecisionSpec, TokenizerFacts},
};

pub const TOOLS: &str = "pkg.nxrt.chat.tools@1";
pub const DECISION_SET: &str = "pkg.nxrt.decision@4";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolBinding {
    pub protocol: String,
    pub prompt: String,
    pub reply: String,
    pub tokenizer: String,
}
impl ToolBinding {
    /// Resolve only at driver admission. An unavailable optional protocol
    /// must leave the public token program accessible.
    pub fn resolve(&self) -> Result<crate::ToolProtocol, crate::ToolProtocolError> {
        let (identity, version) = self.protocol.split_once('@').ok_or_else(|| {
            crate::ToolProtocolError("provide a tool protocol name@revision".into())
        })?;
        crate::ToolProtocol::from_declaration(&crate::ToolProtocolDeclaration {
            identity: identity.into(),
            version: version.into(),
        })
    }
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
    let t: ToolBinding = decode(params, field)?;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionSetBinding {
    pub tokens: String,
    pub tokenizer: TokenizerFacts,
    pub results: DecisionSetResults,
    #[serde(flatten)]
    pub policy: DecisionSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionSetResults {
    pub probabilities: String,
    pub label_logits: String,
    pub prompt_tokens: String,
}

pub(super) fn decision(
    doc: &Document,
    view: &Interface,
    params: &Parameters,
    field: &str,
) -> Result<TokenizerFacts, MetadataError> {
    let program = entry(doc, view, field)?;
    let d: DecisionSetBinding = decode(params, field)?;
    if view.inputs.is_some()
        || view.outputs.is_some()
        || program.publication != Publication::CommitOnly
    {
        return Err(error(format!(
            "{field}: bind a commit_only set program through parameters"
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
    crate::decision::DecisionContract::set_program(&d, program)
        .map_err(|e| error(format!("{field}: {e}")))?;
    let inputs = &d
        .policy
        .set
        .as_ref()
        .ok_or_else(|| error(format!("{field}: missing set")))?
        .inputs;
    let input = |name: &str, dtype, rank| {
        program
            .inputs
            .get(name)
            .filter(|p| p.dtype == dtype && p.shape.len() == rank && p.default.is_none())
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
    let axes = [&sequence, &questions, &offered, &labels[1]];
    if axes
        .iter()
        .enumerate()
        .any(|(index, axis)| !matches!(axis, Dim::Symbol(_)) || axes[..index].contains(axis))
    {
        return Err(error(format!(
            "{field}: bind distinct dynamic sequence, question, option and label axes"
        )));
    }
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
            p.dtype == dtype
                && p.shape == shape
                && !p.optional
                && p.protocol.is_none()
                && p.family == Family::Materialized
        }) {
            return Err(error(format!(
                "{field}.results: bind {name:?} to a required materialized {dtype:?} output with shape {shape:?}"
            )));
        }
    }
    Ok(d.tokenizer)
}
