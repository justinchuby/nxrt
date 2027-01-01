//! Chained proposals carry their own feedback and borrow a fixed verify cut.
use super::*;
use nxrt_metadata::program::{Input, Output};
use std::collections::BTreeSet;

fn compatible(input: &Input, dtype: Dtype, shape: &[Dim]) -> bool {
    input.dtype == dtype
        && input.shape.len() == shape.len()
        && input
            .shape
            .iter()
            .zip(shape)
            .all(|(a, b)| !matches!((a,b),(Dim::Fixed(x),Dim::Fixed(y)) if x!=y))
}
fn scores(o: &Output) -> bool {
    matches!(o.dtype, Dtype::Float16 | Dtype::Float32)
        && matches!(&o.shape[..], [Dim::Fixed(1) | Dim::Symbol(_), _, _])
        && o.shape[2] != Dim::Fixed(0)
}
impl Policy {
    pub(super) fn ids(&self, role: Role) -> &'static str {
        if role == Role::Propose && self.context.is_some() {
            "token_ids"
        } else {
            "input_ids"
        }
    }
    pub(super) fn pairs(&self, role: Role) -> impl Iterator<Item = &Feedback> {
        self.feedback.values().filter(move |f| f.role == role)
    }
    pub(super) fn check_inputs(&self, role: Role, args: &Values) -> Result<()> {
        ensure!(
            self.pairs(role).count() == args.len()
                && self.pairs(role).all(|f| args.contains_key(&f.input)),
            "supply exactly the initial {role:?} feedback inputs"
        );
        Ok(())
    }
    pub(super) fn validate(
        &self,
        draft: &Program,
        target: &Program,
        proposed: &Output,
    ) -> Result<()> {
        ensure!(
            self.max_proposal_width > 0
                && self.alignment == "next_token"
                && self.selection == "greedy",
            "require positive proposal width, next_token alignment and greedy selection"
        );
        let logits = target
            .outputs
            .get("logits")
            .context("verify: expose logits")?;
        ensure!(
            scores(logits) && matches!(logits.shape[1], Dim::Symbol(_)),
            "verify: expose floating logits [1,proposal,vocabulary]"
        );
        for (role, p) in [(Role::Verify, target), (Role::Propose, draft)] {
            ensure!(
                p.publication == Publication::CommitOnly
                    && p.outputs
                        .values()
                        .all(|o| !o.optional && o.family == Family::Materialized),
                "{role:?}: require committed materialized outputs"
            );
            let tokens = self.ids(role);
            let input = p
                .inputs
                .get(tokens)
                .with_context(|| format!("{role:?}: expose {tokens}"))?;
            ensure!(
                ids(input.dtype, &input.shape)
                    && (matches!(input.shape[1], Dim::Symbol(_))
                        || (tokens == "token_ids" && input.shape[1] == Dim::Fixed(1))),
                "{role:?}: bind int64 {tokens} [1,sequence]"
            );
            let mut inputs = BTreeSet::from([tokens]);
            let mut outputs = BTreeSet::from([if role == Role::Verify {
                "logits"
            } else {
                &self.draft
            }]);
            if let Some(ctx) = &self.context {
                if role == Role::Propose {
                    ensure!(inputs.insert(&ctx.input), "context: bind a distinct input");
                    if let Some(next) = &ctx.next {
                        ensure!(outputs.insert(next), "context: bind a distinct successor");
                    }
                    for (key, source) in &self.shared_reads {
                        let i = p
                            .inputs
                            .get(key)
                            .with_context(|| format!("propose: expose shared read {key}"))?;
                        let t = target
                            .inputs
                            .get(source)
                            .with_context(|| format!("verify: expose shared source {source}"))?;
                        ensure!(
                            inputs.insert(key)
                                && self.pairs(Role::Verify).any(|f| &f.input == source)
                                && compatible(i, t.dtype, &t.shape),
                            "shared_reads.{key}: bind a compatible verify feedback input"
                        );
                    }
                } else {
                    ensure!(outputs.insert(&ctx.seed), "bind a distinct context seed");
                }
            }
            for f in self.pairs(role) {
                ensure!(
                    inputs.insert(&f.input) && outputs.insert(&f.output),
                    "{role:?}: supply unique feedback pairs"
                );
                let i = p
                    .inputs
                    .get(&f.input)
                    .with_context(|| format!("{role:?}: expose {}", f.input))?;
                let o = p
                    .outputs
                    .get(&f.output)
                    .with_context(|| format!("{role:?}: expose {}", f.output))?;
                ensure!(
                    compatible(i, o.dtype, &o.shape),
                    "{}: incompatible feedback",
                    f.output
                );
            }
            ensure!(
                inputs.len() == p.inputs.len(),
                "{role:?}: bind every public input"
            );
        }
        if let Some(ctx) = &self.context {
            ensure!(
                self.draft == "draft_logits" && scores(proposed),
                "expose floating draft_logits"
            );
            let seed = target
                .outputs
                .get(&ctx.seed)
                .with_context(|| format!("verify: expose context seed {}", ctx.seed))?;
            let input = draft
                .inputs
                .get(&ctx.input)
                .with_context(|| format!("propose: expose context input {}", ctx.input))?;
            ensure!(
                scores(seed)
                    && compatible(
                        input,
                        seed.dtype,
                        &[Dim::Fixed(1), Dim::Fixed(1), seed.shape[2].clone()]
                    ),
                "incompatible context seed"
            );
            if let Some(next) = &ctx.next {
                let o = draft
                    .outputs
                    .get(next)
                    .with_context(|| format!("propose: expose context successor {next}"))?;
                ensure!(
                    compatible(input, o.dtype, &o.shape),
                    "incompatible context successor"
                );
            }
            if let Some(value) = &self.initial_recycled {
                ensure!(
                    value == "zero" && self.pairs(Role::Propose).next().is_some(),
                    "supply proposal feedback and initial_recycled: zero"
                );
            }
        } else {
            ensure!(
                self.draft == "draft_tokens"
                    && ids(proposed.dtype, &proposed.shape)
                    && !matches!(proposed.shape[1],Dim::Fixed(n) if n==0||n>self.max_proposal_width as u64)
                    && matches!(self.vocabulary, Vocabulary::Identical)
                    && self.shared_reads.is_empty()
                    && self.initial_recycled.is_none()
                    && self.pairs(Role::Propose).next().is_none(),
                "bind stateless int64 draft_tokens with identical vocabulary or supply context and draft_logits"
            );
        }
        Ok(())
    }
}

impl SpeculativeDecoder {
    /// Validate all public proposal inputs against a single symbol table
    /// before publishing the next pair of histories.
    pub(super) fn check_cut(&self, cut: &Cut, draft: &Values) -> Result<()> {
        let Some(ctx) = &self.roles.policy.context else {
            return Ok(());
        };
        let p = &self.runtime.package().declaration().document().programs[&self.roles.propose];
        let mut symbols = Names::new();
        for dim in &p.inputs["token_ids"].shape {
            if let Dim::Symbol(key) = dim {
                symbols.insert(key.clone(), 1);
            }
        }
        let mut check = |key: &str, t: &Tensor| -> Result<()> {
            let i = &p.inputs[key];
            crate::pipeline::program::check_tensor(
                &nxrt_metadata::program::TensorType {
                    dtype: i.dtype,
                    shape: i.shape.clone(),
                },
                t,
                &mut symbols,
                None,
            )
            .with_context(|| format!("propose: incompatible input {key}"))
        };
        check(
            &ctx.input,
            cut.seed.as_deref().context("missing context seed")?,
        )?;
        for (key, source) in &self.roles.policy.shared_reads {
            check(key, &cut.feedback[source])?;
        }
        for (name, tensor) in draft {
            check(name, tensor)?;
        }
        Ok(())
    }
    pub(super) fn initial_draft(&self, mut state: DraftState, budget: Budget) -> Result<Values> {
        let policy = &self.roles.policy;
        ensure!(
            policy.initial_recycled.is_some() == state.zero.is_some(),
            "supply the recycled input and shape exactly for initial_recycled: zero"
        );
        if let Some((name, shape)) = state.zero {
            ensure!(
                policy.pairs(Role::Propose).any(|f| f.input == name)
                    && !state.feedback.contains_key(&name),
                "select a distinct recycled feedback input"
            );
            let p = &self.runtime.package().declaration().document().programs[&self.roles.propose];
            let i = &p.inputs[&name];
            ensure!(
                matches!(&shape[..],[1,1,h] if *h>0 && *h<=budget.bytes/4)
                    && matches!(i.dtype, Dtype::Float16 | Dtype::Float32),
                "recycled input: supply bounded [1,1,hidden] floating storage"
            );
            let dtype = crate::application::feedback_dtype(&name, i.dtype)?;
            state.feedback.insert(
                name,
                Arc::new(self.runtime.allocator().zeros(dtype, shape)?),
            );
        }
        policy.check_inputs(Role::Propose, &state.feedback)?;
        Ok(state.feedback)
    }
}

impl SpeculativeRun<'_> {
    pub(super) fn replay_draft(
        &mut self,
        consumed: &[i64],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Values> {
        if self.draft.is_empty() || consumed.is_empty() {
            return Ok(self.draft.clone());
        }
        Ok(self.chain(consumed.len(), Some(consumed), cancel)?.1)
    }
    pub(super) fn chain(
        &mut self,
        limit: usize,
        teacher: Option<&[i64]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<i64>, Values)> {
        let mut feedback = self.draft.clone();
        let mut seed = self.cut.seed.clone().context("missing accepted context")?;
        let mut token = *self.history.last().context("prime the verifier")?;
        let width = limit.min(self.decoder.roles.policy.max_proposal_width);
        ensure!(
            width <= self.budget.bytes / 8 - self.history.len(),
            "proposal exceeds remaining history budget"
        );
        let mut ids = Vec::new();
        for index in 0..width {
            let policy = &self.decoder.roles.policy;
            let ctx = policy.context.as_ref().context("declare context")?;
            let mut args = feedback;
            args.insert(ctx.input.clone(), seed.clone());
            for (key, source) in &policy.shared_reads {
                args.insert(key.clone(), self.cut.feedback[source].clone());
            }
            let mut values =
                self.decoder
                    .call(Role::Propose, &[token], args, self.budget, cancel)?;
            let logits = values.get("draft_logits").context("missing draft_logits")?;
            ensure!(
                matches!(&logits.shape[..], [1, n, _] if *n>0),
                "propose: supply at least one score row"
            );
            let scores = row(logits, logits.shape[1] - 1)?;
            let winner = crate::speculative::argmax(&scores).context("empty proposal scores")?;
            let mapped = if let Some(map) = &self.decoder.mapping {
                let bytes = map.as_slice();
                ensure!(
                    scores.len() == bytes.len() / 8,
                    "map every draft vocabulary ID exactly once"
                );
                i64::from_le_bytes(bytes[winner * 8..][..8].try_into().unwrap())
            } else {
                ensure!(
                    scores.len() == self.cut.scores.len(),
                    "identical vocabulary size mismatch"
                );
                i64::try_from(winner)?
            };
            token = teacher.map_or(mapped, |ids| ids[index]);
            ids.push(token);
            if let Some(next) = self
                .decoder
                .roles
                .policy
                .context
                .as_ref()
                .and_then(|c| c.next.as_ref())
            {
                seed = values.remove(next).context("missing projected context")?;
            }
            feedback = self.decoder.successors(Role::Propose, &mut values)?;
        }
        Ok((ids, feedback))
    }
}
