//! Verify deterministic drafts on the decoder's provider. The last row
//! always yields a bonus, even when every proposal was accepted.
use super::*;
use crate::{config::GenerateOptions, logits_batch::LogitsBatch, sampling::SamplingRng};
use nxrt_ir::{Attribute, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Input, Limits, Value},
    nn::sampling::{self, Categorical},
};
use nxrt_session::HostTensorRef;

#[derive(Clone, Copy, PartialEq)]
pub(in super::super) struct Plan {
    pub(in super::super) rows: usize,
    pub(in super::super) vocab: usize,
    pub(in super::super) prefix_profile: Prefix,
    pub(in super::super) policy: Option<Categorical>,
}

#[derive(Default)]
pub(super) struct Cache(std::sync::Mutex<Vec<(Plan, Option<InferenceSession>)>>);

/// Row r assumes just the first r proposals have been accepted. Include
/// each token only once, even across the prompt / proposal boundary.
pub(crate) fn visit_prefixes(
    history: &[TokenId],
    draft: &[TokenId],
    vocab: usize,
    mut visit: impl FnMut(usize, &[TokenId]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut seen: Vec<_> = history
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab)
        .collect();
    seen.sort_unstable();
    seen.dedup();
    visit(0, &seen)?;
    for (r, &id) in draft.iter().enumerate() {
        if (id as usize) < vocab
            && let Err(i) = seen.binary_search(&id)
        {
            seen.insert(i, id);
        }
        visit(r + 1, &seen)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    Standalone,
    Target,
    ProposalsAndTarget,
}

// Bound compilation to two shapes per width. Long histories use a single
// membership byte per vocabulary entry, shared across all verification rows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Prefix {
    Disabled,
    Sparse(usize),
    Dense,
}

impl Prefix {
    pub(in super::super) fn for_len(vocab: usize, len: usize) -> Self {
        const LIMIT: usize = 256;
        if len <= LIMIT || vocab <= LIMIT {
            Self::Sparse(LIMIT.min(vocab))
        } else {
            Self::Dense
        }
    }

    fn slots(self) -> anyhow::Result<usize> {
        match self {
            Self::Disabled => anyhow::bail!("presence profile disabled"),
            Self::Sparse(n) => Ok(n),
            Self::Dense => Ok(0),
        }
    }
}

impl Plan {
    // Later rows include exactly the preceding proposals. Testing whether the
    // count is positive collapses repeated IDs across history and proposal steps,
    // including zero padding and the final inactive sentinel.
    pub(in super::super) fn connected_presence(
        self,
        b: &mut GraphBuilder,
        scores: &Value,
        draft: &Value,
    ) -> anyhow::Result<Value> {
        let rows = self.rows as i64;
        let slots = self.prefix_profile.slots()?;
        let total = slots + self.rows;
        let dense = self.prefix_profile == Prefix::Dense;
        let history = b.input(
            "__nxrt_selection_seen",
            if dense {
                DataType::Bool
            } else {
                DataType::Int64
            },
            static_shape([1, if dense { self.vocab } else { slots }]),
        )?;
        let updates = b.input(
            "__nxrt_selection_updates",
            DataType::Float32,
            static_shape([self.rows, total]),
        )?;
        let penalty = b.input(
            "__nxrt_selection_penalty",
            DataType::Float32,
            static_shape([1]),
        )?;
        let mut op = b.ops();
        let recent = op.reshape_to(draft, &[1, rows])?;
        let ids = if dense {
            recent
        } else {
            op.onnx(
                "Concat",
                &[(&history).into(), (&recent).into()],
                &[("axis", Attribute::Int(1))],
            )?
        };
        let indices = op.onnx(
            "Expand",
            &[(&ids).into(), Input::Ints(&[rows, total as i64])],
            &[],
        )?;
        let zeros = op.onnx(
            "Expand",
            &[Input::F32(0.), Input::Ints(&[rows, self.vocab as i64])],
            &[],
        )?;
        let counts = op.onnx(
            "ScatterElements",
            &[(&zeros).into(), (&indices).into(), (&updates).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let seen = op.onnx("Greater", &[(&counts).into(), Input::F32(0.)], &[])?;
        let adjustment = op.onnx(
            "Where",
            &[(&seen).into(), (&penalty).into(), Input::F32(0.)],
            &[],
        )?;
        let adjustment = if dense {
            op.onnx(
                "Where",
                &[(&history).into(), (&penalty).into(), (&adjustment).into()],
                &[],
            )?
        } else {
            adjustment
        };
        Ok(op.sub(scores, &adjustment)?)
    }

    pub(in super::super) fn connected_presence_feeds(
        self,
        history: &[TokenId],
        penalty: f32,
    ) -> anyhow::Result<[(&'static str, Tensor); 3]> {
        self.prefix_feeds(history, penalty, false)
    }

    pub(in super::super) fn prefix_feeds(
        self,
        history: &[TokenId],
        penalty: f32,
        include_current: bool,
    ) -> anyhow::Result<[(&'static str, Tensor); 3]> {
        let slots = self.prefix_profile.slots()?;
        let total = slots + self.rows;
        let mut updates = vec![0f32; self.rows * total];
        for (r, flags) in updates.chunks_exact_mut(total).enumerate() {
            flags[slots..slots + r + usize::from(include_current)].fill(1.);
        }
        let prefix = if self.prefix_profile == Prefix::Dense {
            let mut mask = vec![0u8; self.vocab];
            for &id in history {
                if let Some(flag) = mask.get_mut(id as usize) {
                    *flag = 1;
                }
            }
            Tensor::from_raw(DataType::Bool, vec![1, self.vocab], &mask)?
        } else {
            let mut ids = vec![0i64; slots];
            visit_prefixes(history, &[], self.vocab, |_, seen| {
                anyhow::ensure!(seen.len() <= slots, "presence prefix exceeds profile");
                for (dst, &id) in ids.iter_mut().zip(seen) {
                    *dst = i64::from(id);
                }
                for flags in updates.chunks_exact_mut(total) {
                    flags[..seen.len()].fill(1.);
                }
                Ok(())
            })?;
            Tensor::from_i64(&[1, slots], &ids)?
        };
        Ok([
            ("__nxrt_selection_seen", prefix),
            (
                "__nxrt_selection_updates",
                Tensor::from_f32(&[self.rows, total], &updates)?,
            ),
            (
                "__nxrt_selection_penalty",
                Tensor::from_f32(&[1], &[penalty])?,
            ),
        ])
    }

    pub(super) fn joined(self) -> anyhow::Result<Graph> {
        self.build(Placement::Target)
    }

    pub(in super::super) fn connected(self) -> anyhow::Result<Graph> {
        self.build(Placement::ProposalsAndTarget)
    }

    fn build(self, placement: Placement) -> anyhow::Result<Graph> {
        let joined = placement != Placement::Standalone;
        let mut b = GraphBuilder::new(Limits {
            max_nodes: 96,
            max_inline_bytes: 4096,
        });
        let shape = static_shape([self.rows, 1]);
        let x = if joined {
            let raw = b.input(
                "scores",
                DataType::Float32,
                static_shape([1, self.rows, self.vocab]),
            )?;
            b.ops()
                .reshape_to(&raw, &[self.rows as i64, self.vocab as i64])?
        } else {
            b.input(
                "scores",
                DataType::Float32,
                static_shape([self.rows, self.vocab]),
            )?
        };
        let d = b.input("__nxrt_selection_draft", DataType::Int64, shape.clone())?;
        let x = if self.prefix_profile == Prefix::Dense
            || (placement == Placement::ProposalsAndTarget
                && self.prefix_profile != Prefix::Disabled)
        {
            self.connected_presence(&mut b, &x, &d)?
        } else if let Prefix::Sparse(n) = self.prefix_profile {
            let slots = static_shape([self.rows, n]);
            let indices = b.input("__nxrt_selection_seen", DataType::Int64, slots.clone())?;
            let updates = b.input("__nxrt_selection_updates", DataType::Float32, slots)?;
            b.ops().onnx(
                "ScatterElements",
                &[(&x).into(), (&indices).into(), (&updates).into()],
                &[
                    ("axis", Attribute::Int(1)),
                    ("reduction", Attribute::String(b"add".to_vec())),
                ],
            )?
        } else {
            x
        };
        let ids = if let Some(policy) = self.policy {
            let a = b.input("__nxrt_selection_accept", DataType::Float32, shape.clone())?;
            let r = b.input("__nxrt_selection_resample", DataType::Float32, shape)?;
            policy.verify_deterministic(&mut b.ops(), &x, &d, &a, &r)?
        } else {
            sampling::greedy(&mut b.ops(), &x)?
        };
        let mut op = b.ops();
        let ids = op.reshape_to(&ids, &[1, self.rows as i64])?;
        let draft = op.reshape_to(&d, &[1, self.rows as i64])?;
        let same = op.onnx("Equal", &[(&ids).into(), (&draft).into()], &[])?;
        let end = op.unary("Not", &same)?;
        let flags = op.cast(&end, DataType::Float32)?;
        let index = sampling::greedy(&mut op, &flags)?;
        let token = op.onnx(
            "GatherElements",
            &[(&ids).into(), (&index).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        if joined {
            let scores = op.reshape_to(&x, &[1, (self.rows * self.vocab) as i64])?;
            let valid = super::transition::finite(&mut op, &scores)?;
            let token = op.onnx(
                "Where",
                &[(&valid).into(), (&token).into(), (-1i64).into()],
                &[],
            )?;
            let pair = op.onnx(
                "Concat",
                &[(&index).into(), (&token).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            b.output("verified", &pair)?;
        } else {
            b.output("accepted", &index)?;
            b.output("bonus", &token)?;
        }
        Ok(b.finish()?)
    }

    fn compile(self, ep: Arc<dyn ExecutionProvider>) -> anyhow::Result<InferenceSession> {
        let session = InferenceSession::builder()
            .model_graph(self.build(Placement::Standalone)?, Arc::default())
            .device(DevicePreference::Cpu)
            .execution_provider(ep)
            .runtime_policy(crate::native_decode_device::session_runtime_policy())
            .build()?;
        anyhow::ensure!(
            session.execution_provider_fallback_report().is_none()
                && session
                    .whole_native_graph()
                    .is_some_and(|g| g.num_nodes() == 1
                        && g.nodes()
                            .values()
                            .all(nxrt_session::plugin_interop::is_plugin_fused_node)),
            "provider declined verification graph"
        );
        Ok(session)
    }

    pub(super) fn presence_feeds(
        self,
        history: &[TokenId],
        draft: &[TokenId],
        penalty: f32,
    ) -> anyhow::Result<Vec<(&'static str, Tensor)>> {
        if self.prefix_profile == Prefix::Dense {
            return Ok(self.connected_presence_feeds(history, penalty)?.into());
        }
        let slots = self.prefix_profile.slots()?;
        let shape = [self.rows, slots];
        anyhow::ensure!(
            slots > 0 && draft.len() + 1 == self.rows,
            "invalid presence geometry"
        );
        // Zero updates at index zero pad short prefixes for the cached shape.
        let mut ids = vec![0i64; slots * self.rows];
        let mut updates = vec![0f32; ids.len()];
        visit_prefixes(history, draft, self.vocab, |r, seen| {
            anyhow::ensure!(seen.len() <= slots, "presence prefix exceeds profile");
            for (i, &id) in seen.iter().enumerate() {
                ids[r * slots + i] = i64::from(id);
                updates[r * slots + i] = -penalty;
            }
            Ok(())
        })?;
        Ok(vec![
            ("__nxrt_selection_seen", Tensor::from_i64(&shape, &ids)?),
            (
                "__nxrt_selection_updates",
                Tensor::from_f32(&shape, &updates)?,
            ),
        ])
    }

    pub(in super::super) fn feeds(
        self,
        draft: &[TokenId],
        options: &GenerateOptions,
        rng: &SamplingRng,
    ) -> anyhow::Result<Vec<(&'static str, Tensor)>> {
        anyhow::ensure!(
            draft.len().checked_add(1) == Some(self.rows),
            "verification requires a bonus row"
        );
        let shape = [self.rows, 1];
        let ids: Vec<_> = draft.iter().map(|&t| i64::from(t)).chain([-1]).collect();
        let proposals = Tensor::from_i64(&shape, &ids)?;
        let mut inputs = vec![("__nxrt_selection_draft", proposals)];
        if self.policy.is_some() {
            // Speculate on a clone. A rejected prefix consumes two draws
            // per attempted proposal, and never consumes the suffix.
            let mut stream = rng.clone();
            let (mut a, mut r): (Vec<_>, Vec<_>) = draft
                .iter()
                .map(|_| (stream.value_for(options), stream.value_for(options)))
                .unzip();
            a.push(0.);
            r.push(stream.value_for(options));
            inputs.push(("__nxrt_selection_accept", Tensor::from_f32(&shape, &a)?));
            inputs.push(("__nxrt_selection_resample", Tensor::from_f32(&shape, &r)?));
        }
        Ok(inputs)
    }

    fn run(
        self,
        session: &mut InferenceSession,
        scores: &[u8],
        draft: &[TokenId],
        options: &GenerateOptions,
        rng: &mut SamplingRng,
    ) -> anyhow::Result<(usize, TokenId)> {
        let geometry = [self.rows, self.vocab];
        let feeds = self.feeds(draft, options, rng)?;
        let mut inputs = vec![(
            "scores",
            HostTensorRef::new(DataType::Float32, &geometry, scores)?,
        )];
        for (name, t) in &feeds {
            inputs.push((*name, HostTensorRef::new(t.dtype, &t.shape, t.as_bytes())?));
        }
        let outputs = session.run_scoped_host_inputs(&inputs)?;
        let [n, t] = outputs.as_slice() else {
            bail!("expected accepted length and bonus")
        };
        let scalar = |x: &Tensor| -> anyhow::Result<i64> {
            anyhow::ensure!(
                x.dtype == DataType::Int64 && x.shape == [1, 1],
                "invalid verification output"
            );
            Ok(x.to_vec_i64()[0])
        };
        let accepted = usize::try_from(scalar(n)?)?;
        let token = TokenId::try_from(scalar(t)?)?;
        anyhow::ensure!(
            accepted <= draft.len() && (token as usize) < self.vocab,
            "invalid provider verification result"
        );
        rng.commit_verification(options, draft.len(), accepted);
        Ok((accepted, token))
    }
}

impl super::super::NativeDecodeSession {
    pub(crate) fn verify_on_device(
        &self,
        rows: &LogitsBatch,
        draft: &[TokenId],
        options: &GenerateOptions,
        temperature_last: bool,
        rng: &mut SamplingRng,
    ) -> anyhow::Result<Option<(usize, TokenId)>> {
        let Some(sampler) = &self.device_sampler else {
            return Ok(None);
        };
        let Some((scores, vocab)) = rows.dense_scores() else {
            return Ok(None);
        };
        let policy = if options.selects_greedily() {
            None
        } else {
            // The bonus sentinel must be outside the candidate IDs. The
            // full-vocabulary verifier uses direct indexing instead.
            if options.top_k == 0 || options.top_k >= vocab {
                return Ok(None);
            }
            Some(Categorical {
                temperature: options.temperature,
                temperature_last,
                top_k: options.top_k,
                top_p: options.top_p,
                min_p: options.min_p,
            })
        };
        let plan = Plan {
            rows: rows.len(),
            prefix_profile: Prefix::Disabled,
            vocab,
            policy,
        };
        let mut cache = sampler
            .verifier
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("verification session lock poisoned"))?;
        let i = if let Some(i) = cache.iter().position(|(key, _)| key == &plan) {
            i
        } else {
            let session = plan
                .compile(sampler.ep.clone())
                .map_err(|err| tracing::debug!(%err,"device verification unavailable"))
                .ok();
            // Bound retained profiles across changing draft widths and policies.
            const MAX_PROFILES: usize = 4;
            if cache.len() == MAX_PROFILES {
                cache.remove(0);
            }
            cache.push((plan, session));
            cache.len() - 1
        };
        let Some(session) = cache[i].1.as_mut() else {
            return Ok(None);
        };
        plan.run(session, scores, draft, options, rng).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presence_counts_each_valid_token_once_per_prefix() -> anyhow::Result<()> {
        let mut prefixes = Vec::new();
        visit_prefixes(&[2, 2, 9, 0], &[2, 1, 1], 4, |_, ids| {
            prefixes.push(ids.to_vec());
            Ok(())
        })?;
        assert_eq!(
            prefixes,
            [vec![0, 2], vec![0, 2], vec![0, 1, 2], vec![0, 1, 2]]
        );
        Ok(())
    }

    #[test]
    fn only_verified_draws_advance_the_request() -> anyhow::Result<()> {
        let scores = Tensor::from_f32(
            &[3, 4],
            &[100., 0., 1., 2., 0., 100., 1., 2., 0., 1., 100., 2.],
        )?;
        for greedy in [false, true] {
            let options = GenerateOptions {
                greedy,
                temperature: 0.8,
                top_k: 3,
                ..Default::default()
            };
            let plan = Plan {
                rows: 3,
                prefix_profile: Prefix::Disabled,
                vocab: 4,
                policy: (!greedy).then_some(Categorical {
                    temperature: 0.8,
                    temperature_last: true,
                    top_k: 3,
                    top_p: 0.9,
                    min_p: 0.,
                }),
            };
            let mut session = InferenceSession::from_graph(plan.build(Placement::Standalone)?)?;
            for (draft, n, draws) in [([3, 1], 0, 2), ([0, 3], 1, 4), ([0, 1], 2, 5)] {
                let mut rng = SamplingRng::new(Some(42));
                let mut expected = rng.clone();
                assert_eq!(
                    plan.run(&mut session, scores.as_bytes(), &draft, &options, &mut rng)?,
                    (n, n as TokenId)
                );
                for _ in 0..draws {
                    expected.value_for(&options);
                }
                let sample = GenerateOptions {
                    greedy: false,
                    ..options.clone()
                };
                assert_eq!(rng.value_for(&sample), expected.value_for(&sample));
            }
        }
        Ok(())
    }
}
