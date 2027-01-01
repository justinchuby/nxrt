//! Split-role greedy decoding over public, effect-free tensor programs.
//! A round owns its tentative feedback until acceptance and replay succeed.
use super::ProgramAssembly;
use crate::pipeline::program::{Budget, ProgramRuntime};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::program::{Dim, Dtype, Family, Interface, Names, Program, Publication};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const ID: &str = "pkg.nxrt.speculation";
type Values = Names<Arc<Tensor>>;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Feedback {
    role: String,
    input: String,
    output: String,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Vocabulary {
    kind: String,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    max_proposal_width: usize,
    vocabulary: Vocabulary,
    selection: String,
    alignment: String,
    draft: String,
    feedback: Names<Feedback>,
}
#[derive(Debug, Serialize)]
pub struct Roles {
    pub propose: String,
    pub verify: String,
    #[serde(flatten)]
    policy: Policy,
}
fn ids(dtype: Dtype, shape: &[Dim]) -> bool {
    dtype == Dtype::Int64 && matches!(shape, [Dim::Fixed(1) | Dim::Symbol(_), _])
}
impl Roles {
    pub(crate) fn read(view: &Interface, programs: &Names<Program>) -> Result<Self> {
        let roles = view.programs.as_ref()
            .context("graph acceptance requires a separate accepted-output proof, bind propose and verify for split speculation")?;
        ensure!(
            roles.len() == 2 && view.program.is_none(),
            "bind exactly propose and verify"
        );
        let propose = roles.get("propose").context("missing propose role")?;
        let verify = roles.get("verify").context("missing verify role")?;
        let draft = programs.get(propose).context("missing proposal program")?;
        let target = programs
            .get(verify)
            .context("missing verification program")?;
        let params = view
            .parameters
            .as_ref()
            .context("declare the proposal policy")?;
        let output = params
            .get("draft")
            .and_then(|v| v.as_str())
            .context("name the draft output")?;
        let proposed = draft
            .outputs
            .get(output)
            .with_context(|| format!("propose: expose {output} as a public output"))?;
        if output == "draft_logits" {
            let context = params
                .get("context")
                .context("declare context for chained proposals")?;
            let seed = context
                .get("seed")
                .and_then(|s| s.as_str())
                .context("declare context.seed")?;
            ensure!(
                target.outputs.contains_key(seed),
                "verify: expose context seed {seed}"
            );
            if let Some(next) = context.get("next").and_then(|s| s.as_str()) {
                ensure!(
                    draft.outputs.contains_key(next),
                    "propose: expose context successor {next}"
                );
            }
            bail!(
                "draft_logits requires a chained proposal driver with embedding and context binding"
            );
        }
        let policy: Policy = serde_json::from_value(serde_json::to_value(params)?)
            .context("bind greedy token proposals")?;
        ensure!(
            policy.max_proposal_width > 0
                && policy.alignment == "next_token"
                && policy.selection == "greedy"
                && policy.vocabulary.kind == "identical",
            "require positive proposal width, next_token alignment, greedy selection and identical vocabulary"
        );
        ensure!(
            output == "draft_tokens"
                && ids(proposed.dtype, &proposed.shape)
                && !matches!(proposed.shape[1],Dim::Fixed(n) if n==0 || n>policy.max_proposal_width as u64),
            "propose: supply int64 draft_tokens [1,proposal]"
        );
        for (role, p) in [("propose", draft), ("verify", target)] {
            ensure!(
                p.publication == Publication::CommitOnly
                    && p.outputs
                        .values()
                        .all(|o| !o.optional && o.family == Family::Materialized),
                "{role}: require committed materialized outputs"
            );
            let input = p.inputs.get("input_ids").context("expose input_ids")?;
            ensure!(
                ids(input.dtype, &input.shape) && matches!(input.shape[1], Dim::Symbol(_)),
                "{role}: bind int64 input_ids [1,dynamic sequence]"
            );
        }
        let logits = target
            .outputs
            .get("logits")
            .context("verify: expose logits")?;
        ensure!(
            matches!(logits.dtype, Dtype::Float16 | Dtype::Float32)
                && matches!(
                    &logits.shape[..],
                    [Dim::Fixed(1) | Dim::Symbol(_), Dim::Symbol(_), _]
                ),
            "verify: expose floating logits [1,proposal,vocabulary]"
        );
        let mut inputs = std::collections::BTreeSet::new();
        let mut outputs = std::collections::BTreeSet::new();
        for (name, f) in &policy.feedback {
            ensure!(
                f.role == "verify"
                    && f.input != "input_ids"
                    && f.output != "logits"
                    && inputs.insert(&f.input)
                    && outputs.insert(&f.output),
                "feedback.{name}: bind a unique verify pair"
            );
            let i = target
                .inputs
                .get(&f.input)
                .with_context(|| format!("verify: expose {}", f.input))?;
            let o = target
                .outputs
                .get(&f.output)
                .with_context(|| format!("verify: expose {}", f.output))?;
            ensure!(
                i.dtype == o.dtype
                    && i.shape.len() == o.shape.len()
                    && i.shape
                        .iter()
                        .zip(&o.shape)
                        .all(|(a, b)| !matches!((a,b),(Dim::Fixed(x),Dim::Fixed(y)) if x!=y)),
                "feedback.{name}: incompatible successor"
            );
        }
        ensure!(
            draft.inputs.len() == 1 && target.inputs.len() == inputs.len() + 1,
            "bind all other role inputs as private feedback"
        );
        Ok(Self {
            propose: propose.clone(),
            verify: verify.clone(),
            policy,
        })
    }
    pub(super) fn bind(self, assembly: ProgramAssembly, key: &str) -> Result<SpeculativeDecoder> {
        let runtime = assembly.steps.prepare(
            &assembly.product,
            &[&self.propose, &self.verify],
            &assembly.options.resources,
            &Default::default(),
            Default::default(),
            assembly.options.allocator,
        )?;
        runtime
            .package()
            .interfaces()
            .get(key)
            .context("missing speculation interface")?
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(SpeculativeDecoder {
            roles: self,
            runtime,
            _resources: assembly.resources,
        })
    }
}

/// One prepared pair. Each priming call starts an independent private history.
pub struct SpeculativeDecoder {
    roles: Roles,
    runtime: ProgramRuntime,
    _resources: crate::EngineResources,
}
struct Cut {
    feedback: Values,
    scores: Vec<f32>,
}
pub struct SpeculativeRun<'a> {
    decoder: &'a mut SpeculativeDecoder,
    budget: Budget,
    history: Vec<i64>,
    cut: Cut,
    phase: Phase,
}
enum Phase {
    Ready,
    Correction(i64),
    Stopped,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Round {
    /// Only these tokens advanced the program history.
    pub consumed: Vec<i64>,
    /// The selected mismatch is pending until consume_correction succeeds.
    pub correction: Option<i64>,
    /// A terminal choice is reported without consumption.
    pub stop: Option<i64>,
}

fn row(t: &Tensor, index: usize) -> Result<Vec<f32>> {
    let width = t.shape[2];
    let bytes = t.try_as_host_bytes()?;
    let stride = bytes.len() / t.shape[1];
    let data = &bytes[index * stride..][..stride];
    let scores: Vec<f32> = match t.dtype {
        DataType::Float32 => data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        DataType::Float16 => data
            .chunks_exact(2)
            .map(|v| half::f16::from_le_bytes([v[0], v[1]]).to_f32())
            .collect(),
        _ => bail!("verify: expected float32 or float16 logits"),
    };
    ensure!(
        width > 0 && scores.len() == width && scores.iter().all(|v| v.is_finite()),
        "verify: require nonempty finite scores"
    );
    Ok(scores)
}
impl SpeculativeDecoder {
    fn call(
        &mut self,
        verify: bool,
        ids: &[i64],
        mut args: Values,
        budget: Budget,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Values> {
        ensure!(
            !ids.is_empty() && ids.len() <= budget.bytes / 8,
            "input_ids: supply a nonempty sequence within budget"
        );
        let key = if verify {
            &self.roles.verify
        } else {
            &self.roles.propose
        };
        args.insert(
            "input_ids".into(),
            Arc::new(self.runtime.allocator().from_i64(&[1, ids.len()], ids)?),
        );
        Ok(self.runtime.run_shared(key, args, budget, cancel)?.values)
    }
    fn verify(
        &mut self,
        ids: &[i64],
        feedback: &Values,
        budget: Budget,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Cut, Arc<Tensor>)> {
        let mut values = self.call(true, ids, feedback.clone(), budget, cancel)?;
        let logits = values.remove("logits").context("missing verify.logits")?;
        ensure!(
            matches!(&logits.shape[..],[1,n,v] if *n==ids.len() && *v>0),
            "verify: expected one score row per input"
        );
        let scores = row(&logits, ids.len() - 1)?;
        let mut next = Names::new();
        let mut symbols = Names::new();
        let program = &self.runtime.package().declaration().document().programs[&self.roles.verify];
        for f in self.roles.policy.feedback.values() {
            let value = values
                .remove(&f.output)
                .context("missing feedback successor")?;
            let input = &program.inputs[&f.input];
            crate::pipeline::program::check_tensor(
                &nxrt_metadata::program::TensorType {
                    dtype: input.dtype,
                    shape: input.shape.clone(),
                },
                &value,
                &mut symbols,
                None,
            )
            .with_context(|| format!("{}: incompatible feedback for {}", f.output, f.input))?;
            next.insert(f.input.clone(), value);
        }
        Ok((
            Cut {
                feedback: next,
                scores,
            },
            logits,
        ))
    }
    /// Supply the prompt and initial verify tensors keyed by public input.
    /// The budget applies to each program call and caps retained token history.
    pub fn prime(
        &mut self,
        prompt: &[i64],
        feedback: Names<Arc<Tensor>>,
        budget: Budget,
        cancel: &dyn Fn() -> bool,
    ) -> Result<SpeculativeRun<'_>> {
        let pairs = &self.roles.policy.feedback;
        ensure!(
            pairs.len() == feedback.len()
                && pairs.values().all(|f| feedback.contains_key(&f.input)),
            "supply exactly the initial verify feedback inputs"
        );
        ensure!(prompt.iter().all(|&v| v >= 0), "negative prompt token");
        let (cut, _) = self.verify(prompt, &feedback, budget, cancel)?;
        ensure!(
            prompt
                .iter()
                .all(|&v| usize::try_from(v).is_ok_and(|n| n < cut.scores.len())),
            "prompt token outside vocabulary"
        );
        Ok(SpeculativeRun {
            decoder: self,
            budget,
            history: prompt.to_vec(),
            cut,
            phase: Phase::Ready,
        })
    }
}
impl SpeculativeRun<'_> {
    pub fn history(&self) -> &[i64] {
        &self.history
    }
    pub fn next_scores(&self) -> &[f32] {
        &self.cut.scores
    }
    pub fn pending_correction(&self) -> Option<i64> {
        match self.phase {
            Phase::Correction(id) => Some(id),
            _ => None,
        }
    }
    fn advance(&mut self, ids: &[i64], cancel: &dyn Fn() -> bool) -> Result<(Cut, Arc<Tensor>)> {
        ensure!(
            ids.len() <= self.budget.bytes / 8 - self.history.len(),
            "token history exceeds budget"
        );
        let (cut, logits) = self
            .decoder
            .verify(ids, &self.cut.feedback, self.budget, cancel)?;
        ensure!(
            cut.scores.len() == self.cut.scores.len(),
            "verify vocabulary changed"
        );
        Ok((cut, logits))
    }
    pub fn consume_correction(&mut self, cancel: &dyn Fn() -> bool) -> Result<()> {
        let token = self.pending_correction().context("no pending correction")?;
        let (cut, _) = self.advance(&[token], cancel)?;
        ensure!(!cancel(), "cancelled before publishing correction");
        self.cut = cut;
        self.history.push(token);
        self.phase = Phase::Ready;
        Ok(())
    }
    /// Verify a bounded proposal. On mismatch replay only the accepted prefix
    /// against the original feedback before making any part of the round visible.
    pub fn round(
        &mut self,
        limit: usize,
        stop: &[i64],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Round> {
        ensure!(
            matches!(self.phase, Phase::Ready),
            "terminal run or unconsumed correction"
        );
        let mut result = Round {
            consumed: vec![],
            correction: None,
            stop: None,
        };
        if limit == 0 {
            return Ok(result);
        }
        let vocab = self.cut.scores.len();
        let valid = |id: i64| usize::try_from(id).is_ok_and(|n| n < vocab);
        ensure!(
            stop.iter().copied().all(valid),
            "stop ID outside target vocabulary"
        );
        let values = self
            .decoder
            .call(false, &self.history, Names::new(), self.budget, cancel)?;
        let draft = values.get("draft_tokens").context("missing draft_tokens")?;
        let cap = self.decoder.roles.policy.max_proposal_width;
        ensure!(
            draft.dtype == DataType::Int64
                && matches!(&draft.shape[..],[1,n] if (1..=cap).contains(n)),
            "expected 1 to {cap} proposed IDs"
        );
        let ids: Vec<_> = draft
            .try_as_host_bytes()?
            .chunks_exact(8)
            .take(limit)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(
            ids.iter().copied().all(valid),
            "draft token outside target vocabulary"
        );
        drop(values);
        let (candidate, logits) = self.advance(&ids, cancel)?;
        let mut choice =
            crate::speculative::argmax(&self.cut.scores).context("missing saved choice")? as i64;
        for (index, &id) in ids.iter().enumerate() {
            if stop.contains(&choice) {
                result.stop = Some(choice);
                break;
            }
            if id != choice {
                result.correction = Some(choice);
                break;
            }
            result.consumed.push(id);
            if index + 1 < ids.len() {
                choice = crate::speculative::argmax(&row(&logits, index)?)
                    .context("empty verifier row")? as i64;
            }
        }
        drop(logits);
        let accepted = if result.consumed.len() == ids.len() {
            Some(candidate)
        } else {
            drop(candidate);
            if result.consumed.is_empty() {
                None
            } else {
                let replay = self.advance(&result.consumed, cancel)?.0;
                ensure!(
                    crate::speculative::argmax(&replay.scores) == Some(choice as usize),
                    "verifier replay changed the next choice, supply a causal program"
                );
                Some(replay)
            }
        };
        ensure!(!cancel(), "cancelled before publishing speculative round");
        if let Some(cut) = accepted {
            self.cut = cut;
            self.history.extend_from_slice(&result.consumed);
        }
        self.phase = if let Some(id) = result.correction {
            Phase::Correction(id)
        } else if result.stop.is_some() {
            Phase::Stopped
        } else {
            Phase::Ready
        };
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
