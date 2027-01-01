//! Optional explicit tensor feedback, independent of any importer or session.
use super::{check::error, *};
use crate::{BatchLayout, MetadataError, ShapeRecurrence, StateAliasing, StateUpdate};
pub const ID: &str = "pkg.nxrt.tensor_feedback";
pub const CONTRACT: &str = "pkg.nxrt.tensor_feedback@1";

/// Optional constraints on an explicit tensor pair.
#[derive(Debug, Clone, Default, PartialEq, JsonSchema, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateHint {
    /// State service group name (defaults to `"model_state"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Aliasing contract (defaults to [`StateAliasing::Forbidden`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aliasing: Option<StateAliasing>,
    /// Layout label (defaults to `"contiguous"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
    /// Sequence axis when the state varies along a sequence dimension.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_axis: Option<usize>,
    /// Shape recurrence across steps (defaults to [`ShapeRecurrence::Invariant`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrence: Option<ShapeRecurrence>,
    /// State update discipline (defaults to [`StateUpdate::Replace`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update: Option<StateUpdate>,
    /// Optional explicit batch layout (defaults to `RequestAligned { axis: 0 }` for rank >= 1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_layout: Option<BatchLayout>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Initial {
    Input,
    GraphDefault,
    Zeros,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub output: String,
    pub initial: Initial,
    pub hints: StateHint,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Feedback {
    pub bindings: Names<Binding>,
}
impl Feedback {
    pub fn interface(&self, initial: &str, advance: &str) -> Result<Interface, MetadataError> {
        Ok(Interface {
            program: None,
            programs: Some(
                [
                    ("initial".into(), initial.into()),
                    ("advance".into(), advance.into()),
                ]
                .into(),
            ),
            inputs: None,
            outputs: None,
            contract: Some(CONTRACT.into()),
            parameters: Some(
                [(
                    "bindings".into(),
                    serde_json::to_value(&self.bindings).map_err(|e| error(e.to_string()))?,
                )]
                .into(),
            ),
            requirement: Requirement::Optional,
        })
    }

    /// Check both roles and the direct call that supplies the default.
    /// Graph resolution separately proves each omitted initializer.
    pub fn decode(view: &Interface, programs: &Names<Program>) -> Result<Self, MetadataError> {
        let roles = view
            .programs
            .as_ref()
            .filter(|roles| {
                roles.len() == 2 && roles.contains_key("initial") && roles.contains_key("advance")
            })
            .ok_or_else(|| error("bind exactly initial and advance roles for tensor feedback"))?;
        if view.contract.as_deref() != Some(CONTRACT)
            || view.inputs.is_some()
            || view.outputs.is_some()
            || view.program.is_some()
        {
            return Err(error(
                "bind tensor feedback by its two program roles and explicit parameter bindings only",
            ));
        }
        let get = |name: &str| {
            programs
                .get(&roles[name])
                .ok_or_else(|| error(format!("declare the {name} program {}", roles[name])))
        };
        let first = get("initial")?;
        let p = get("advance")?;
        let value = serde_json::to_value(&view.parameters).map_err(|e| error(e.to_string()))?;
        let feedback: Self = serde_json::from_value(value)
            .map_err(|e| error(format!("parameters: supply tensor feedback bindings, {e}")))?;
        if feedback.bindings.is_empty() {
            return Err(error("supply at least one tensor feedback binding"));
        }
        validate_successors(p, feedback.bindings.iter().map(|(k, b)| (k, &b.output)))?;
        let mut expected = p.clone();
        let Some(Step::Invoke(call)) = expected.body.first_mut() else {
            return Err(error("use a direct invocation for tensor feedback"));
        };
        let mut groups = Names::new();
        for (input, binding) in &feedback.bindings {
            let output = &binding.output;
            let hint = &binding.hints;
            if binding.initial == Initial::GraphDefault {
                if call.inputs.remove(input) != Some(Operand::Name(input.clone())) {
                    return Err(error(format!(
                        "bindings.{input}: bind the graph input directly to use its initializer"
                    )));
                }
                expected.inputs.remove(input);
            }
            let group = hint.group.as_deref().unwrap_or("model_state");

            let (Some(x), Some(y)) = (p.inputs.get(input), p.outputs.get(output)) else {
                return Err(error(format!(
                    "restore mutation {input} -> {output} on the final graph"
                )));
            };
            let rank = x.shape.len();
            let varying = match &hint.recurrence {
                Some(
                    ShapeRecurrence::Bounded { axis, .. } | ShapeRecurrence::Growing { axis, .. },
                ) => Some(*axis),
                _ => None,
            };
            if y.family != Family::Materialized
                || y.optional
                || y.protocol.is_some()
                || x.default.is_some()
            {
                return Err(error(format!(
                    "bindings.{input}: bind a required input and a materialized successor {output}"
                )));
            }
            if binding.initial == Initial::Zeros {
                for (i, dim) in x.shape.iter().enumerate() {
                    if matches!(dim, Dim::Symbol(_)) != (Some(i) == varying) {
                        return Err(error(format!(
                            "bindings.{input}: initialize only the varying axis at zero and declare every other extent"
                        )));
                    }
                }
            }
            if x.dtype != y.dtype
                || rank != y.shape.len()
                || x.shape.iter().zip(&y.shape).enumerate().any(|(i, (a, b))| {
                    Some(i) != varying
                        && a != b
                        && !(binding.initial == Initial::Zeros
                            && matches!((a, b), (Dim::Fixed(_), Dim::Symbol(_))))
                })
                || [
                    varying,
                    hint.sequence_axis,
                    hint.batch_layout
                        .as_ref()
                        .and_then(BatchLayout::request_axis),
                    hint.batch_layout
                        .as_ref()
                        .and_then(BatchLayout::packed_axis),
                ]
                .into_iter()
                .flatten()
                .any(|axis| axis >= rank)
            {
                return Err(error(format!(
                    "bindings.{input} must match dtype, invariant dimensions and axes for {output} at rank {rank}"
                )));
            }
            if group.trim().is_empty() || hint.aliasing == Some(StateAliasing::Required) {
                return Err(error(format!(
                    "bindings.{input} needs a named group and must allow separate feedback storage"
                )));
            }
            let policy = (
                hint.aliasing.unwrap_or_default(),
                hint.layout.as_deref().unwrap_or("contiguous").to_owned(),
                hint.sequence_axis,
                hint.update.clone().unwrap_or(StateUpdate::Replace),
            );
            if groups
                .insert(group.to_owned(), policy.clone())
                .is_some_and(|old| old != policy)
            {
                return Err(error(format!(
                    "bindings.{input} conflicts with group {group}, align group policies or separate the mutations"
                )));
            }
        }
        if &expected != first {
            return Err(error(
                "initial must equal advance with only the declared graph defaults omitted",
            ));
        }
        Ok(feedback)
    }
}

/// Check direct tensor feedback provenance independently of the extent
/// recurrence and initialization policy of the consuming contract.
pub fn validate_successors<'a>(
    p: &Program,
    pairs: impl IntoIterator<Item = (&'a String, &'a String)>,
) -> Result<(), MetadataError> {
    if p.publication != Publication::CommitOnly
        || p.body.iter().skip(1).any(|step| {
            !matches!(
                step,
                Step::Emit(Emit {
                    mode: Mode::Replace,
                    ..
                })
            )
        })
    {
        return Err(error(
            "tensor feedback requires one direct call followed by committed replacement outputs",
        ));
    }
    let Some(Step::Invoke(call)) = p.body.first() else {
        return Err(error("use a direct invocation for tensor feedback"));
    };
    // Only a graph result can advance a feedback binding. Matching dtype
    // and shape alone would also accept re-emitting the previous input.
    let results = call
        .outputs
        .values()
        .collect::<std::collections::BTreeSet<_>>();
    let mut sources = std::collections::BTreeMap::new();
    for step in &p.body[1..] {
        if let Step::Emit(emit) = step {
            let result = match &emit.value {
                Some(Operand::Name(value)) if results.contains(value) => Some(value),
                _ => None,
            };
            sources
                .entry(&emit.output)
                .and_modify(|source| *source = None)
                .or_insert(result);
        }
    }
    let mut outputs = std::collections::BTreeSet::new();
    for (input, output) in pairs {
        let Some(Some(source)) = sources.get(output) else {
            return Err(error(format!(
                "bindings.{input}: publish {output} exactly once from a graph result"
            )));
        };
        if !outputs.insert(source) {
            return Err(error(format!(
                "bindings.{input}: choose a unique successor instead of {output}"
            )));
        }
        if !call
            .inputs
            .values()
            .any(|operand| matches!(operand,Operand::Name(name) if name==input))
        {
            return Err(error(format!(
                "bindings.{input}: feed the declared input to the graph"
            )));
        }
    }
    Ok(())
}
