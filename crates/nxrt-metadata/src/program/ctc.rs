//! Frame-synchronous decoding of an explicit valid prefix per batch row.
use super::*;
use crate::{MetadataError, schema::DecodingVocabulary};
use check::error;
use std::collections::BTreeSet;

pub const CONTRACT: &str = "pkg.nxrt.ctc@1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ctc {
    kind: String,
    pub scores: String,
    pub lengths: String,
    pub time_axis: usize,
    pub class_axis: usize,
    pub collapse_repeats: bool,
    pub blank_id: u32,
    pub vocabulary: DecodingVocabulary,
}

impl Ctc {
    pub fn bind(view: &Interface, programs: &Names<Program>) -> Result<Self, MetadataError> {
        if view.contract.as_deref() != Some(CONTRACT) || view.programs.is_some() {
            return Err(error(format!("select a single program with {CONTRACT}")));
        }
        let p = view
            .program
            .as_ref()
            .and_then(|key| programs.get(key))
            .ok_or_else(|| error("program: select a declared CTC head"))?;
        let c: Self = assets::decode(
            view.parameters
                .as_ref()
                .ok_or_else(|| error("parameters: supply frame decoding parameters"))?,
            "parameters",
        )?;
        if c.kind != "ctc" || !matches!((c.time_axis, c.class_axis), (1, 2) | (2, 1)) {
            return Err(error(
                "parameters: use ctc with distinct time and class axes after the batch axis",
            ));
        }
        let public = |name: &str| {
            p.outputs
                .get(name)
                .filter(|o| !o.optional && o.family == Family::Materialized)
                .ok_or_else(|| {
                    error(format!(
                        "parameters: bind {name:?} to a required materialized output"
                    ))
                })
        };
        let scores = public(&c.scores)?;
        let lengths = public(&c.lengths)?;
        if scores.dtype != Dtype::Float32
            || scores.shape.len() != 3
            || lengths.dtype != Dtype::Int64
            || lengths.shape != scores.shape[..1]
        {
            return Err(error(
                "parameters: supply rank-three float32 scores and one int64 valid length per batch row",
            ));
        }
        let v = &c.vocabulary;
        let count = v.tokens.len();
        if v.source != "inline"
            || count == 0
            || v.size != Some(count)
            || c.blank_id as usize >= count
            || matches!(scores.shape[c.class_axis],Dim::Fixed(n) if n!=count as u64)
        {
            return Err(error(
                "parameters.vocabulary: supply one inline token per class, matching size and an in-range blank_id",
            ));
        }
        let tokens: BTreeSet<_> = v.tokens.iter().collect();
        if v.ignored_tokens
            .iter()
            .chain(&v.word_delimiter)
            .any(|s| s.is_empty() || !tokens.contains(s))
        {
            return Err(error(
                "parameters.vocabulary: use nonempty ignored tokens and delimiter present in the vocabulary",
            ));
        }
        Ok(c)
    }
}
