//! Verify deterministic drafts on the decoder's provider. The last row
//! always yields a bonus, even when every proposal was accepted.
use super::*;
use crate::{config::GenerateOptions, logits_batch::LogitsBatch, sampling::SamplingRng};
use nxrt_ir::{Attribute, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    nn::sampling::{self, Categorical},
};
use nxrt_session::HostTensorRef;

#[derive(Clone, Copy, PartialEq)]
struct Plan {
    rows: usize,
    vocab: usize,
    policy: Option<Categorical>,
}

#[derive(Default)]
pub(super) struct Cache(std::sync::Mutex<Vec<(Plan, Option<InferenceSession>)>>);

impl Plan {
    fn graph(self) -> anyhow::Result<Graph> {
        let mut b = GraphBuilder::new(Limits {
            max_nodes: 96,
            max_inline_bytes: 4096,
        });
        let shape = static_shape([self.rows, 1]);
        let x = b.input(
            "scores",
            DataType::Float32,
            static_shape([self.rows, self.vocab]),
        )?;
        let d = b.input("draft", DataType::Int64, shape.clone())?;
        let ids = if let Some(policy) = self.policy {
            let a = b.input("accept", DataType::Float32, shape.clone())?;
            let r = b.input("resample", DataType::Float32, shape)?;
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
        b.output("accepted", &index)?;
        b.output("bonus", &token)?;
        Ok(b.finish()?)
    }

    fn compile(self, ep: Arc<dyn ExecutionProvider>) -> anyhow::Result<InferenceSession> {
        let session = InferenceSession::builder()
            .model_graph(self.graph()?, Arc::default())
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

    fn run(
        self,
        session: &mut InferenceSession,
        scores: &[u8],
        draft: &[TokenId],
        options: &GenerateOptions,
        rng: &mut SamplingRng,
    ) -> anyhow::Result<(usize, TokenId)> {
        anyhow::ensure!(
            draft.len().checked_add(1) == Some(self.rows),
            "verification requires a bonus row"
        );
        let shape = [self.rows, 1];
        let ids: Vec<_> = draft.iter().map(|&t| i64::from(t)).chain([-1]).collect();
        let proposals = Tensor::from_i64(&shape, &ids)?;
        let geometry = [self.rows, self.vocab];
        let mut inputs = vec![
            (
                "scores",
                HostTensorRef::new(DataType::Float32, &geometry, scores)?,
            ),
            (
                "draft",
                HostTensorRef::new(DataType::Int64, &shape, proposals.as_bytes())?,
            ),
        ];
        let (accept, resample);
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
            accept = Tensor::from_f32(&shape, &a)?;
            resample = Tensor::from_f32(&shape, &r)?;
            inputs.push((
                "accept",
                HostTensorRef::new(DataType::Float32, &shape, accept.as_bytes())?,
            ));
            inputs.push((
                "resample",
                HostTensorRef::new(DataType::Float32, &shape, resample.as_bytes())?,
            ));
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
        if self.policy.is_some() {
            for _ in 0..2 * accepted + if accepted == draft.len() { 1 } else { 2 } {
                rng.value_for(options);
            }
        }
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
                vocab: 4,
                policy: (!greedy).then_some(Categorical {
                    temperature: 0.8,
                    temperature_last: true,
                    top_k: 3,
                    top_p: 0.9,
                    min_p: 0.,
                }),
            };
            let mut session = InferenceSession::from_graph(plan.graph()?)?;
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
