//! Portable bindings for driver-selected tokens from one logits entry.
use super::*;
use crate::MetadataError;
use check::error;
pub const CONTRACT: &str = "pkg.nxrt.text.generate@1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chat {
    /// One required oriented uint8 [1,H,W,3] tensor, shared across token steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rgb: Option<String>,
    /// Package-relative UTF-8 Jinja source.
    pub template: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_template: Option<String>,
    /// Exact output dialect for tool-aware generation. Ordinary chat may
    /// supply definitions to a template without interpreting the reply.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_protocol: Option<crate::ToolProtocolDeclaration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bos_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eos_token: Option<String>,
    /// A rendered prompt may already contain its boundary tokens.
    pub add_special: bool,
    pub parse_special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat: Option<Chat>,
    pub tokenizer: String,
    pub add_special: bool,
    pub parse_special: bool,
    pub ids: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positions: Option<String>,
    pub logits: String,
    pub feedback: String,
    pub max_rows: usize,
    pub vocab_size: usize,
    /// Input embedding rows, when different from the logits width.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_vocab_size: Option<usize>,
    pub stop_ids: Vec<u32>,
    pub sampling: serde_json::Value,
}

impl Generation {
    pub fn input_rows(&self) -> usize {
        self.input_vocab_size.unwrap_or(self.vocab_size)
    }
    pub fn interface(&self, entry: &str) -> Result<Interface, MetadataError> {
        self.validate()?;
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
    pub fn decode(view: &Interface) -> Result<Self, MetadataError> {
        if view.contract.as_deref() != Some(CONTRACT)
            || view.program.is_none()
            || view.programs.is_some()
            || view.inputs.is_some()
            || view.outputs.is_some()
        {
            return Err(error(
                "bind one generation program with explicit parameter ports",
            ));
        }
        let params = view
            .parameters
            .as_ref()
            .ok_or_else(|| error("supply generation parameters"))?;
        let b: Self = assets::decode(params, "generation parameters")?;
        b.validate()?;
        Ok(b)
    }
    fn validate(&self) -> Result<(), MetadataError> {
        if !(1..=u32::MAX as usize).contains(&self.input_rows()) {
            return Err(error(
                "supply a positive input_vocab_size within the token ID range",
            ));
        }
        if self.feedback != "matching_zero"
            || !(1..=i64::MAX as usize).contains(&self.max_rows)
            || !(1..=u32::MAX as usize).contains(&self.vocab_size)
        {
            return Err(error(
                "use matching_zero with positive max_rows and vocab_size",
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        if !self.sampling.is_object()
            || self
                .stop_ids
                .iter()
                .any(|&id| id as usize >= self.vocab_size || !seen.insert(id))
        {
            return Err(error(
                "declare sampling policy and distinct in-range stop_ids",
            ));
        }
        Ok(())
    }
}
