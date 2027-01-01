//! Single-sequence text embeddings with a declared reduction over token rows.
use super::*;
use crate::{MetadataError, PoolingKind};
use check::error;

pub const CONTRACT: &str = "pkg.nxrt.text.embedding@1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Embedding {
    pub tokenizer: String,
    pub add_special: bool,
    pub ids: String,
    pub hidden: String,
    pub max_tokens: usize,
    pub input_vocab: usize,
    pub pooling: PoolingKind,
    pub normalize: bool,
}

impl Embedding {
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
        doc: &Document,
        view: &Interface,
        field: &str,
    ) -> Result<(), MetadataError> {
        let program = view
            .program
            .as_ref()
            .and_then(|k| doc.programs.get(k))
            .ok_or_else(|| error(format!("{field}: select one embedding program")))?;
        if self.max_tokens == 0
            || self.input_vocab == 0
            || view.inputs.is_some()
            || view.outputs.is_some()
        {
            return Err(error(format!(
                "{field}: supply positive max_tokens and input_vocab and bind ports in parameters"
            )));
        }
        let input = program
            .inputs
            .get(&self.ids)
            .ok_or_else(|| error(format!("{field}.ids: unknown input {}", self.ids)))?;
        let out = program
            .outputs
            .get(&self.hidden)
            .ok_or_else(|| error(format!("{field}.hidden: unknown output {}", self.hidden)))?;
        if program.inputs.len() != 1
            || input.dtype != Dtype::Int64
            || !matches!(input.shape.as_slice(), [Dim::Fixed(1), Dim::Symbol(_)])
            || out.dtype != Dtype::Float32
            || out.shape.len() != 3
            || out.shape[..2] != input.shape
            || !matches!(out.shape[2], Dim::Fixed(n) if n > 0)
            || out.optional
            || out.protocol.is_some()
            || out.family != Family::Materialized
            || program.publication != Publication::CommitOnly
        {
            return Err(error(format!(
                "{field}: bind one int64 [1,sequence] input and committed float32 [1,sequence,width] rows with a positive fixed width, got {input:?} and {out:?} in {:?} with {} inputs",
                program.publication,
                program.inputs.len()
            )));
        }
        Ok(())
    }
}
