//! Graph acceptance and split-role greedy decoding over public tensor programs.
//! A round owns its tentative feedback until acceptance and replay succeed.
mod acceptance;
pub use acceptance::AcceptedTokens;
mod chain;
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
    role: Role,
    input: String,
    output: String,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Vocabulary {
    Identical,
    Mapped { artifact: String },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Propose,
    Verify,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ContextPorts {
    seed: String,
    input: String,
    next: Option<String>,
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
    context: Option<ContextPorts>,
    shared_weight: Option<String>,
    #[serde(default)]
    shared_reads: Names<String>,
    initial_recycled: Option<String>,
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
        let roles = view
            .programs
            .as_ref()
            .context("bind propose and verify for split speculation")?;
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
        let policy: Policy = serde_json::from_value(serde_json::to_value(params)?)
            .context("bind greedy proposal policy")?;
        ensure!(
            view.inputs.is_none() && view.outputs.is_none(),
            "bind public role ports directly without remapping"
        );
        policy.validate(draft, target, proposed)?;
        Ok(Self {
            propose: propose.clone(),
            verify: verify.clone(),
            policy,
        })
    }
    pub(super) fn bind(self, assembly: ProgramAssembly, key: &str) -> Result<SpeculativeDecoder> {
        let assets = assembly.product.assets();
        if let Some(weight) = &self.policy.shared_weight {
            ensure!(
                assets.get(weight).is_some_and(|a| !a.as_slice().is_empty()),
                "supply nonempty shared weight {weight}"
            );
        }
        let mapping = match &self.policy.vocabulary {
            Vocabulary::Identical => None,
            Vocabulary::Mapped { artifact } => {
                let bytes = assets
                    .get(artifact)
                    .with_context(|| format!("include mapping {artifact}"))?;
                ensure!(
                    !bytes.as_slice().is_empty() && bytes.as_slice().len() % 8 == 0,
                    "{artifact}: supply complete little-endian int64 IDs"
                );
                Some(bytes.clone())
            }
        };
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
            mapping,
            runtime,
            _resources: assembly.resources,
        })
    }
}

/// Independent proposal feedback and an optional public recycled input to
/// initialize with zeros. The caller supplies the concrete hidden extent.
#[derive(Default)]
pub struct DraftState {
    pub feedback: Names<Arc<Tensor>>,
    pub zero: Option<(String, Vec<usize>)>,
}

/// One prepared pair. Each priming call starts an independent private history.
pub struct SpeculativeDecoder {
    roles: Roles,
    mapping: Option<nxrt_ir::TensorBytes>,
    runtime: ProgramRuntime,
    _resources: crate::EngineResources,
}
struct Cut {
    seed: Option<Arc<Tensor>>,
    feedback: Values,
    scores: Vec<f32>,
}
pub struct SpeculativeRun<'a> {
    decoder: &'a mut SpeculativeDecoder,
    budget: Budget,
    history: Vec<i64>,
    cut: Cut,
    draft: Values,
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

/// Borrow one logical score row. Only the committed continuation needs a
/// materialized score vector, intermediate verification and draft rows use
/// their winning token directly.
fn score_row(t: &Tensor, index: usize) -> Result<impl ExactSizeIterator<Item = f32> + '_> {
    let [1, rows, width] = t.shape[..] else {
        bail!("logits: supply [1, rows, vocabulary] for speculative decoding")
    };
    ensure!(
        width > 0 && index < rows,
        "logits: row {index} requires a nonempty vocabulary and fewer than {rows} preceding rows"
    );
    let stride = match t.dtype {
        DataType::Float32 => 4,
        DataType::Float16 => 2,
        _ => bail!("logits: expected float32 or float16 scores"),
    };
    let bytes = t.try_as_host_bytes()?;
    let size = bytes.len() / rows;
    let data = &bytes[index * size..][..size];
    Ok(data.chunks_exact(stride).map(|v| match v {
        [a, b] => half::f16::from_le_bytes([*a, *b]).to_f32(),
        [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]),
        _ => unreachable!("fixed-width score"),
    }))
}

fn winner(t: &Tensor, index: usize) -> Result<usize> {
    let scores = score_row(t, index)?;
    let mut finite = true;
    let best = crate::speculative::argmax_values(scores.inspect(|x| finite &= x.is_finite()))
        .context("logits: supply a nonempty vocabulary")?;
    ensure!(finite, "logits: require finite scores in row {index}");
    Ok(best)
}
impl SpeculativeDecoder {
    fn call(
        &mut self,
        role: Role,
        ids: &[i64],
        mut args: Values,
        budget: Budget,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Values> {
        ensure!(
            !ids.is_empty() && ids.len() <= budget.bytes / 8,
            "input_ids: supply a nonempty sequence within budget"
        );
        let key = if role == Role::Verify {
            &self.roles.verify
        } else {
            &self.roles.propose
        };
        args.insert(
            self.roles.policy.ids(role).into(),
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
        let mut values = self.call(Role::Verify, ids, feedback.clone(), budget, cancel)?;
        let logits = values.remove("logits").context("missing verify.logits")?;
        ensure!(
            matches!(&logits.shape[..],[1,n,v] if *n==ids.len() && *v>0),
            "verify: expected one score row per input"
        );
        let scores: Vec<_> = score_row(&logits, ids.len() - 1)?.collect();
        ensure!(
            scores.iter().all(|v| v.is_finite()),
            "verify: require nonempty finite scores"
        );
        let seed = self
            .roles
            .policy
            .context
            .as_ref()
            .map(|c| {
                let hidden = values
                    .get(&c.seed)
                    .context("verify: missing context seed")?;
                ensure!(
                    matches!(&hidden.shape[..],[1,n,h] if *n==ids.len() && *h>0),
                    "verify: supply one context row per input"
                );
                let bytes = hidden.try_as_host_bytes()?;
                let start = bytes.len() - bytes.len() / ids.len();
                Ok::<_, anyhow::Error>(Arc::new(self.runtime.allocator().from_raw(
                    hidden.dtype,
                    vec![1, 1, hidden.shape[2]],
                    &bytes[start..],
                )?))
            })
            .transpose()?;
        let next = self.successors(Role::Verify, &mut values)?;
        Ok((
            Cut {
                seed,
                feedback: next,
                scores,
            },
            logits,
        ))
    }
    fn successors(&self, role: Role, values: &mut Values) -> Result<Values> {
        let key = match role {
            Role::Propose => &self.roles.propose,
            Role::Verify => &self.roles.verify,
        };
        let mut next = Names::new();
        let mut symbols = Names::new();
        let program = &self.runtime.package().declaration().document().programs[key];
        for f in self.roles.policy.pairs(role) {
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
        Ok(next)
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
        self.prime_with_draft(prompt, feedback, DraftState::default(), budget, cancel)
    }
    /// The draft cache precedes the last prompt token. It never aliases the verifier's mutable history.
    pub fn prime_with_draft(
        &mut self,
        prompt: &[i64],
        feedback: Values,
        draft: DraftState,
        budget: Budget,
        cancel: &dyn Fn() -> bool,
    ) -> Result<SpeculativeRun<'_>> {
        let draft = self.initial_draft(draft, budget)?;
        self.roles.policy.check_inputs(Role::Verify, &feedback)?;
        ensure!(prompt.iter().all(|&v| v >= 0), "negative prompt token");
        let (cut, _) = self.verify(prompt, &feedback, budget, cancel)?;
        ensure!(
            prompt
                .iter()
                .all(|&v| usize::try_from(v).is_ok_and(|n| n < cut.scores.len())),
            "prompt token outside vocabulary"
        );
        if let Some(mapping) = &self.mapping {
            ensure!(
                mapping
                    .as_slice()
                    .chunks_exact(8)
                    .all(
                        |v| usize::try_from(i64::from_le_bytes(v.try_into().unwrap()))
                            .is_ok_and(|n| n < cut.scores.len())
                    ),
                "mapping contains a hole or invalid target ID"
            );
        }
        self.check_cut(&cut, &draft)?;
        Ok(SpeculativeRun {
            draft,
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
        let draft = self.replay_draft(&[token], cancel)?;
        let (cut, _) = self.advance(&[token], cancel)?;
        self.decoder.check_cut(&cut, &draft)?;
        ensure!(!cancel(), "cancelled before publishing correction");
        self.cut = cut;
        self.draft = draft;
        self.history.push(token);
        self.phase = Phase::Ready;
        Ok(())
    }
    fn token_block(&mut self, limit: usize, cancel: &dyn Fn() -> bool) -> Result<Vec<i64>> {
        let values = self.decoder.call(
            Role::Propose,
            &self.history,
            Names::new(),
            self.budget,
            cancel,
        )?;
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

        Ok(ids)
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
        let (ids, draft) = if self.cut.seed.is_some() {
            self.chain(limit, None, cancel)?
        } else {
            (self.token_block(limit, cancel)?, Names::new())
        };
        ensure!(
            ids.iter().copied().all(valid),
            "draft token outside target vocabulary"
        );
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
                choice = i64::try_from(winner(&logits, index)?)?;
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
        let draft = if result.consumed.len() == ids.len() {
            draft
        } else {
            drop(draft);
            self.replay_draft(&result.consumed, cancel)?
        };
        if let Some(cut) = &accepted {
            self.decoder.check_cut(cut, &draft)?;
        }
        ensure!(!cancel(), "cancelled before publishing speculative round");
        self.draft = draft;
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
