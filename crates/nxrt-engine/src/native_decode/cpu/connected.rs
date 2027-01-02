//! Run a deterministic proposal chain and the target verifier in one claimed
//! graph. Only the proposal prefix through the anchor is exact. The later
//! proposal state stays internal. The target remains private until the normal
//! verifier boundary, where existing accepted-prefix handling takes over.
use super::*;
use crate::native_speculative::dynamic_k::DynamicDraftWidth;
use crate::{config::GenerateOptions, sampling::SamplingRng};
use device_sampler::verify::Plan;
use nxrt_mobius::nn::sampling::Categorical;
use nxrt_session::DeviceBindingOutputs;
mod graph;
#[cfg(test)]
pub(crate) use graph::check;
const FIRST: &str = "__nxrt_peer_a_";
const DRAFT: &str = "__nxrt_selection_draft";

// Only the anchor exports exact recurrent state. Subsequent steps expose
// just the proposed ID and feed their transient state to the next copy.
fn step_prefix(step: usize) -> String {
    format!("__nxrt_peer_step_{step}_")
}

#[derive(Default)]
pub(crate) struct Cache {
    target: Option<Arc<()>>,
    entries: Vec<(Plan, Option<InferenceSession>)>,
}

pub(crate) struct Candidate {
    base: usize,
    origin: Arc<()>,
    outputs: DeviceBindingOutputs,
    plan: Plan,
}

impl Candidate {
    pub(crate) fn install(
        self,
        s: &mut NativeDecodeSession,
        batch: &[TokenId],
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        anyhow::ensure!(
            self.base == s.current_len
                && s.device_sampler
                    .as_ref()
                    .is_some_and(|a| Arc::ptr_eq(&self.origin, &a.identity))
                && self.plan.rows == batch.len(),
            "discard a stale verification candidate before advancing state"
        );
        s.with_host_past(|decoder, previous, undo| {
            decoder.decode_cpu_step(
                batch,
                decoder.current_len,
                NativeCpuSelection::Verified {
                    rows: self.plan.rows,
                    vocab: self.plan.vocab,
                },
                &[],
                NativeCpuForwardPurpose::Generation,
                previous,
                undo,
                Some(self.outputs),
            )
        })
    }
}

fn eligible(s: &NativeDecodeSession, rows: usize) -> bool {
    s.uses_shared_outputs()
        && s.cpu_kv.is_none()
        && s.cuda.is_none()
        && s.fixed_pipeline.is_none()
        && !s.has_resident_plan()
        && !s.has_request_static_inputs()
        && s.prefix_window.is_none()
        && s.compact_gqa.is_empty()
        && s.prefill_chunk_size.is_none()
        && !s.past.is_empty()
        && s.semantic_payload_scope.is_some()
        && s.check_fixed_attention_context(s.current_len, rows).is_ok()
}

impl Cache {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose(
        &mut self,
        target: &mut NativeDecodeSession,
        history: &[TokenId],
        peer: &mut NativeDecodeSession,
        tokens: &[TokenId],
        hidden: &[(String, Tensor)],
        k: usize,
        options: &GenerateOptions,
        chain: &crate::ProcessorChain,
        rng: &SamplingRng,
    ) -> anyhow::Result<Option<(Vec<TokenId>, Candidate)>> {
        anyhow::ensure!(
            (1..=super::super::backend::DEVICE_TOKEN_LOOP_MAX_K).contains(&k)
                && hidden.len() == 1
                && !tokens.is_empty(),
            "connected proposal expects one activation and a bounded proposal chain"
        );
        let rows = k + 1;
        if !peer.compressed_state.is_empty()
            || !eligible(target, rows)
            || !eligible(peer, tokens.len() + k - 1)
            || chain.has_dynamic_passthrough()
        {
            return Ok(None);
        }
        let vocab = |s: &NativeDecodeSession| {
            s.session
                .outputs()
                .iter()
                .find(|o| o.name == s.logits && o.dtype == DataType::Float32)
                .and_then(|v| v.shape.last()?.as_static())
        };
        let Some(size) = vocab(target).filter(|&n| Some(n) == vocab(peer)) else {
            return Ok(None);
        };
        let order = crate::processors::verification_presence_order(chain, options);
        let presence_slots = if order.is_some() {
            if history.len().saturating_add(k) > Plan::PREFIX_CAPACITY {
                return Ok(None);
            }
            Plan::PREFIX_CAPACITY.min(size)
        } else {
            0
        };
        let policy = if options.selects_greedily() {
            None
        } else if options.top_k > 0 && options.top_k < size {
            Some(Categorical {
                top_k: options.top_k,
                top_p: options.top_p,
                min_p: options.min_p,
                temperature: options.temperature,
                temperature_last: order
                    .or_else(|| crate::processors::device_portable_temperature_last(chain))
                    .unwrap_or(false),
            })
        } else {
            return Ok(None);
        };
        let plan = Plan {
            rows,
            vocab: size,
            presence_slots,
            policy,
        };
        let Some(a) = target.device_sampler.as_ref() else {
            return Ok(None);
        };
        let Some(source) = a.source.as_deref() else {
            return Ok(None);
        };
        let Some(other) = peer
            .device_sampler
            .as_ref()
            .and_then(|d| d.source.as_deref())
        else {
            return Ok(None);
        };
        if !self
            .target
            .as_ref()
            .is_some_and(|t| Arc::ptr_eq(t, &a.identity))
        {
            self.entries.clear();
            self.target = Some(a.identity.clone());
        }
        let slot = if let Some(i) = self.entries.iter().position(|(p, _)| *p == plan) {
            i
        } else {
            let compile = || -> anyhow::Result<InferenceSession> {
                let graph = graph::compose(
                    source.graph().clone(),
                    other.graph().clone(),
                    &graph::Ports::from_session(target)?,
                    &graph::Ports::from_session(peer)?,
                    plan,
                    &hidden[0].0,
                    super::super::verify_traces::MTP_HIDDEN_OUTPUT,
                )?;
                let s = source.connected_builder(graph, other)?.build()?;
                anyhow::ensure!(
                    s.execution_provider_fallback_report().is_none()
                        && s.whole_native_graph().is_some_and(|g| g.num_nodes() == 1
                            && g.nodes()
                                .values()
                                .all(nxrt_session::plugin_interop::is_plugin_fused_node)),
                    "provider declined connected graph"
                );
                let n = target.session.outputs().len();
                let m = peer.session.outputs().len();
                let matches = |outputs: &[nxrt_session::IoMeta],
                               session: &NativeDecodeSession,
                               prefix: &str| {
                    outputs
                        .iter()
                        .zip(session.session.outputs())
                        .all(|(o, expected)| {
                            let Some(name) = o.name.strip_prefix(prefix) else {
                                return false;
                            };
                            if expected.name == session.logits {
                                name == device_sampler::transition::TOKEN
                                    && o.dtype == DataType::Int64
                            } else {
                                name == expected.name && o.dtype == expected.dtype
                            }
                        })
                };
                anyhow::ensure!(
                    s.outputs().len() == n + m + k - 1
                        && matches(&s.outputs()[..n], target, "")
                        && matches(&s.outputs()[n..n + m], peer, FIRST)
                        && s.outputs()[n + m..].iter().enumerate().all(|(i, output)| {
                            output.dtype == DataType::Int64
                                && output.name.strip_prefix(&step_prefix(i + 1))
                                    == Some(device_sampler::transition::TOKEN)
                        }),
                    "connected profile changed component output order"
                );
                Ok(s)
            };
            if self.entries.len() == DynamicDraftWidth::MAX_RUNGS {
                self.entries.remove(0);
            }
            self.entries.push((
                plan,
                compile().map_err(|err| tracing::debug!(%err,"provider declined connected proposal and verification")).ok(),
            ));
            self.entries.len() - 1
        };
        let Some(profile) = &mut self.entries[slot].1 else {
            return Ok(None);
        };
        target.past.require_host_completion()?;
        peer.past.require_host_completion()?;
        let base = target.current_len;
        let origin = a.identity.clone();
        let first_base = peer.current_len;
        let mut owned = target.prepare_cpu_step_inputs_with_cache(
            &vec![0; rows],
            rows,
            base,
            base + rows,
            &[],
            false,
            false,
        )?;
        let token = target
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("missing verification tokens")?;
        owned.retain(|(n, _)| n != token);
        for (name, t) in plan.feeds(&vec![0; k], options, rng)? {
            if name != DRAFT {
                owned.push((name.to_owned(), t));
            }
        }
        if presence_slots > 0 {
            for (name, t) in plan.connected_presence_feeds(history, options.presence_penalty)? {
                owned.push((name.to_owned(), t));
            }
        }
        let first = peer.prepare_cpu_step_inputs_with_cache(
            tokens,
            tokens.len(),
            first_base,
            base + 1,
            hidden,
            true,
            false,
        )?;
        owned.extend(
            first
                .into_iter()
                .map(|(name, t)| (format!("{FIRST}{name}"), t)),
        );
        for step in 1..k {
            let prefix = step_prefix(step);
            let extra = peer.prepare_cpu_step_inputs_with_cache(
                &[0],
                1,
                base + step,
                base + step + 1,
                &[(hidden[0].0.clone(), Tensor::from_f32(&[1, 1, 1], &[0.])?)],
                true,
                false,
            )?;
            for (name, t) in extra {
                if name != hidden[0].0
                    && Some(name.as_str()) != peer.step_input_name(NativeStepInputSource::TokenIds)
                {
                    owned.push((format!("{prefix}{name}"), t));
                }
            }
        }
        target.release_step_transient_buffers();
        peer.release_step_transient_buffers();
        let names = peer
            .kv_inputs
            .iter()
            .map(|n| format!("{FIRST}{n}"))
            .collect::<Vec<_>>();
        let mut feeds = owned
            .iter()
            .map(|(name, t)| (name.as_str(), t))
            .collect::<Vec<_>>();
        for name in &target.kv_inputs {
            feeds.push((
                name.as_str(),
                &***target.past.get(name).context("missing target state")?,
            ));
        }
        for (name, port) in peer.kv_inputs.iter().zip(&names) {
            feeds.push((
                port.as_str(),
                &***peer.past.get(name).context("missing proposal state")?,
            ));
        }
        let mut outputs = NativeDecodeSession::run_with_shared_state(
            profile,
            &feeds,
            target
                .shared_state_allocator
                .as_ref()
                .context("connected graph needs a shared allocator")?,
            target
                .semantic_payload_scope
                .as_ref()
                .context("connected graph needs a state scope")?,
            |name| {
                if let Some(peer_name) = name.strip_prefix(FIRST) {
                    peer.present_to_past
                        .get(peer_name)
                        .and_then(|past| peer.state_bindings.get(past))
                } else {
                    target
                        .present_to_past
                        .get(name)
                        .and_then(|past| target.state_bindings.get(past))
                }
            },
            &target.state_bindings,
            &target.logits,
            None,
            rows,
            rows,
            base + rows,
            target.shared_state_pool.as_ref(),
            &mut [],
            &[],
            None,
        )?;
        anyhow::ensure!(
            outputs.len() == profile.outputs().len(),
            "connected output count changed"
        );
        let mut first = outputs.split_off(target.session.outputs().len());
        // Validate every tentative ID before committing the exact anchor.
        let mut draft = Vec::with_capacity(k);
        draft.push(0);
        for output in first.drain(peer.session.outputs().len()..) {
            let t = output.context("missing proposal")?;
            anyhow::ensure!(
                t.dtype == DataType::Int64 && t.shape == [1, 1, 1],
                "proposal must be a single INT64 value"
            );
            let id = TokenId::try_from(t.to_vec_i64()[0])?;
            anyhow::ensure!((id as usize) < size, "invalid proposal");
            draft.push(id);
        }
        let result = peer.with_host_past(|s, previous, undo| {
            s.decode_cpu_step(
                tokens,
                first_base,
                NativeCpuSelection::Selected(size),
                hidden,
                NativeCpuForwardPurpose::Generation,
                previous,
                undo,
                Some(first),
            )
        })?;
        let NativeCpuDecodeResult::Token(id) = result else {
            bail!("missing first proposal")
        };
        draft[0] = id;
        Ok(Some((
            draft,
            Candidate {
                outputs,
                plan,
                base,
                origin,
            },
        )))
    }
}
pub(crate) fn enabled(k: usize) -> bool {
    k > 0 && super::super::backend::device_token_loop_k_from_env() >= k.max(2)
}
