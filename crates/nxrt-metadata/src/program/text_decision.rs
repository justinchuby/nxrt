//! Text-only probability heads. Decision revisions with media and question
//! sets have different ports and must be admitted separately.
use super::*;
use crate::{MetadataError, schema::DecisionSpec};
use check::error;
use std::num::NonZeroUsize;

pub const CONTRACT: &str = "pkg.nxrt.decision@1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextDecision {
    pub tokenizer: String,
    pub input_vocab: NonZeroUsize,
    pub max_tokens: NonZeroUsize,
    pub tokens: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub option_count: Option<String>,
    pub probabilities: String,
    pub policy: DecisionSpec,
}

impl TextDecision {
    pub fn interface(&self, entry: &str) -> Result<Interface, MetadataError> {
        let parameters =
            serde_json::from_value(serde_json::to_value(self).map_err(|e| error(e.to_string()))?)
                .map_err(|e| error(e.to_string()))?;
        Ok(Interface {
            program: Some(entry.into()),
            programs: None,
            inputs: None,
            outputs: None,
            contract: Some(CONTRACT.into()),
            parameters: Some(parameters),
            requirement: Requirement::Optional,
        })
    }

    pub(super) fn validate(
        &self,
        view: &Interface,
        programs: &Names<Program>,
        field: &str,
    ) -> Result<(), MetadataError> {
        let p = view
            .program
            .as_ref()
            .and_then(|k| programs.get(k))
            .ok_or_else(|| error(format!("{field}: bind one text decision program")))?;
        let spec = &self.policy;
        if spec.workflow.is_some()
            || spec.set.is_some()
            || !spec.images.is_empty()
            || !spec.media.is_empty()
            || spec.spoken_instructions.is_some()
            || spec.prompt_template.trim().is_empty()
            || view.inputs.is_some()
            || view.outputs.is_some()
        {
            return Err(error(format!(
                "{field}: decision@1 requires a text template and no nested workflow, media or question set"
            )));
        }
        spec.input_policy
            .as_ref()
            .ok_or_else(|| error(format!("{field}: declare decision input policy")))?
            .validate_definition(spec.max_options.get())
            .map_err(|e| error(format!("{field}.policy: {e}")))?;
        if p.inputs.len() != 1 + usize::from(self.option_count.is_some())
            || !p.inputs.get(&self.tokens).is_some_and(|t| {
                t.dtype == Dtype::Int64
                    && matches!(t.shape.as_slice(), [Dim::Fixed(1), Dim::Symbol(_)])
                    && t.default.is_none()
            })
            || self.option_count.as_ref().is_some_and(|key| {
                !p.inputs.get(key).is_some_and(|c| {
                    c.dtype == Dtype::Int64 && c.shape == [Dim::Fixed(1)] && c.default.is_none()
                })
            })
        {
            return Err(error(format!(
                "{field}: supply int64 tokens [1,sequence] and only the declared int64 option_count [1]"
            )));
        }
        if p.publication != Publication::CommitOnly
            || !p.outputs.get(&self.probabilities).is_some_and(|o| {
                o.dtype == Dtype::Float32
                    && !o.optional
                    && o.protocol.is_none()
                    && o.family == Family::Materialized
                    && matches!(
                        o.shape.as_slice(),
                        [Dim::Symbol(_)] | [Dim::Fixed(1), Dim::Symbol(_)]
                    )
            })
        {
            return Err(error(format!(
                "{field}: bind committed float32 probabilities [options] or [1,options]"
            )));
        }
        Ok(())
    }
}
