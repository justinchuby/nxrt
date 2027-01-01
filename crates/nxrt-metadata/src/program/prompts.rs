//! Optional fixed-width positive or paired negative and positive prompt rows.
use super::{assets::decode, check::error, *};
use crate::MetadataError;

pub const CONTRACT: &str = "pkg.nxrt.prompt_rows@1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptRows {
    pub tokenizer: String,
    pub tokens: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_present: Option<String>,
}
impl PromptRows {
    pub fn interface(&self, program: &str) -> Result<Interface, MetadataError> {
        let parameters =
            serde_json::from_value(serde_json::to_value(self).map_err(|e| error(e.to_string()))?)
                .map_err(|e| error(e.to_string()))?;
        Ok(Interface {
            program: Some(program.into()),
            programs: None,
            inputs: None,
            outputs: None,
            contract: Some(CONTRACT.into()),
            parameters: Some(parameters),
            requirement: Requirement::Optional,
        })
    }

    pub fn bind(
        view: &Interface,
        programs: &Names<Program>,
    ) -> Result<(Self, [u64; 2]), MetadataError> {
        if view.contract.as_deref() != Some(CONTRACT) || view.programs.is_some() {
            return Err(error(format!("select one program with {CONTRACT}")));
        }
        let p = view
            .program
            .as_ref()
            .and_then(|k| programs.get(k))
            .ok_or_else(|| error("program: select a declared prompt program"))?;
        let rows: Self = decode(
            view.parameters
                .as_ref()
                .ok_or_else(|| error("parameters: declare tokenizer and prompt inputs"))?,
            "parameters",
        )?;
        let Some(Input {
            dtype: Dtype::Int64,
            shape,
            default: None,
            present_as: None,
        }) = p.inputs.get(&rows.tokens)
        else {
            return Err(error(format!(
                "tokens: bind {:?} to a required int64 matrix",
                rows.tokens
            )));
        };
        let [Dim::Fixed(batch @ (1 | 2)), Dim::Fixed(n @ 1..)] = shape.as_slice() else {
            return Err(error("tokens: use one or two fixed-width nonempty rows"));
        };
        if let Some(flag) = &rows.negative_present
            && (*batch != 2
                || !p.inputs.get(flag).is_some_and(|i| {
                    i.dtype == Dtype::Bool
                        && i.shape.is_empty()
                        && i.default.is_none()
                        && i.present_as.is_none()
                }))
        {
            return Err(error(format!(
                "negative_present: bind {flag:?} to a required boolean scalar for paired rows"
            )));
        }
        Ok((rows, [*batch, *n]))
    }
}
