//! Check graph-owned acceptance at assembly. The application sees only public
//! ports, never instruction registers or private component outputs.
use super::{
    check::error,
    resolve::{Instruction, Issue, Outcome, Signature, TypedPlan},
    *,
};
use crate::MetadataError;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Port {
    component: String,
    output: String,
}
#[derive(Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum Path {
    Component(Port),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verification {
    target_output: Port,
    accepted_path: Path,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Vocabulary {
    Identical,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    proposer: String,
    target: String,
    #[serde(rename = "vocabulary")]
    _vocabulary: Vocabulary,
    max_proposal_width: usize,
    // An author assertion cannot be used to authorize stochastic acceleration.
    #[serde(rename = "distribution_preserving", default)]
    _claim: bool,
    verification: Verification,
}

/// Public facts for a graph that already selects accepted token IDs.
#[derive(Clone, Debug, Serialize)]
pub struct GraphAcceptance {
    pub prompt: String,
    pub max_proposal_width: usize,
    #[serde(skip)]
    proposer: String,
    #[serde(skip)]
    output: Port,
}
impl GraphAcceptance {
    pub(super) fn read(view: &Interface, programs: &Names<Program>) -> Result<Self, MetadataError> {
        let program = view
            .program
            .as_ref()
            .and_then(|k| programs.get(k))
            .ok_or_else(|| error("select a public graph acceptance program"))?;
        if view.contract.as_deref() != Some(SPECULATION)
            || view.inputs.is_some()
            || view.outputs.is_some()
            || view.programs.is_some()
        {
            return Err(error("bind graph acceptance directly to one program"));
        }
        let params: Parameters = serde_json::from_value(
            serde_json::to_value(&view.parameters).map_err(|e| error(e.to_string()))?,
        )
        .map_err(|e| {
            error(format!(
                "declare proposer, target and graph verification parameters: {e}"
            ))
        })?;
        let Path::Component(path) = params.verification.accepted_path;
        if params.max_proposal_width == 0
            || params.proposer == params.target
            || path != params.verification.target_output
            || path.component != params.target
            || path.output.is_empty()
        {
            return Err(error(
                "use a positive proposal width and match verification.accepted_path to the distinct target and its target_output",
            ));
        }
        let (prompt, input) = program
            .inputs
            .first_key_value()
            .ok_or_else(|| error("supply a prompt tensor"))?;
        let tokens = program
            .outputs
            .get("tokens")
            .ok_or_else(|| error("expose the accepted tokens output"))?;
        if program.inputs.len() != 1
            || input.default.is_some()
            || input.present_as.is_some()
            || program.outputs.len() != 1
            || tokens.optional
            || tokens.family != Family::Materialized
            || tokens.dtype != Dtype::Int64
            || input.dtype != Dtype::Int64
            || input.shape.len() != 2
            || tokens.shape.len() != 2
            || input.shape[0] != tokens.shape[0]
        {
            return Err(error(
                "bind one required int64 [batch,sequence] prompt and one materialized int64 tokens output with the same batch",
            ));
        }
        Ok(Self {
            prompt: prompt.clone(),
            max_proposal_width: params.max_proposal_width,
            proposer: params.proposer,
            output: path,
        })
    }
    pub(super) fn check_components(&self, doc: &Document) -> Result<(), MetadataError> {
        for key in [&self.proposer, &self.output.component] {
            if !matches!(doc.components.get(key),Some(Component::Graph{slots,..}) if slots.is_empty())
            {
                return Err(error(format!(
                    "bind {key:?} to an effect-free graph without opaque state"
                )));
            }
        }
        Ok(())
    }
    pub(super) fn prove(
        &self,
        plan: &TypedPlan,
        components: &[(String, Outcome<Signature>)],
    ) -> Outcome<Option<Instruction>> {
        let invalid = |why: &str| Issue::Invalid(format!("graph acceptance: {why}"));
        // Lowering has expanded function calls and bound actual graph ports.
        let [
            Instruction::Invoke {
                component: a,
                inputs: args,
                outputs: draft,
            },
            Instruction::Invoke {
                component: b,
                inputs: verify,
                outputs: results,
            },
            Instruction::Emit {
                output: 0,
                mode: Mode::Replace,
                value: Some(emitted),
                ..
            },
        ] = plan.body.as_slice()
        else {
            return Err(invalid(
                "send proposals directly to the verifier and emit its accepted result once",
            ));
        };
        let (proposer, _) = &components[a.0];
        let (target, signature) = &components[b.0];
        if proposer != &self.proposer || target != &self.output.component {
            return Err(invalid("invoke the declared proposer and target in order"));
        }
        let prompt = plan.inputs[&self.prompt];
        if !args.contains(&Some(prompt)) || !verify.contains(&Some(prompt)) {
            return Err(invalid("bind the same prompt to the proposer and verifier"));
        }
        let used: std::collections::BTreeSet<_> = verify.iter().flatten().map(|r| r.0).collect();
        let mut links = draft.iter().filter(|r| used.contains(&r.0));
        let edge = links
            .next()
            .ok_or_else(|| invalid("feed the proposal output into the verifier"))?;
        let ty = &plan.types[edge.0];
        if links.next().is_some() || ty.dtype != Dtype::Int64 || ty.shape.len() != 2 {
            return Err(invalid("bind one int64 [batch,proposal] draft edge"));
        }
        let index = signature
            .as_ref()
            .map_err(Clone::clone)?
            .outputs
            .keys()
            .position(|k| k == &self.output.output)
            .ok_or_else(|| invalid("verification.target_output must name a verifier output"))?;
        if results.get(index) != Some(emitted) {
            return Err(invalid(
                "emit tokens from verification.target_output without substitution",
            ));
        }
        match ty.shape[1] {
            Dim::Fixed(n) if n > 0 && n <= self.max_proposal_width as u64 => Ok(None),
            Dim::Fixed(_) => Err(invalid(
                "draft width must be positive and within max_proposal_width",
            )),
            Dim::Symbol(_) => Ok(Some(Instruction::CheckExtent {
                value: *edge,
                axis: 1,
                min: 1,
                max: self.max_proposal_width,
                field: "max_proposal_width",
            })),
        }
    }
}
