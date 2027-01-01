//! Two dependent invocations in one graph. Only the first candidate becomes
//! current. The second is leased to the continuation until its next policy call.
use super::*;
use device_sampler::transition::{DRAW, RECENT, TOKEN, append, window_graph};
use device_sampler::verify::Plan;
use nxrt_ir::{Graph, ValueId, sample_logits::DeviceSampleParams};
use nxrt_mobius::nn::sampling::Categorical;
use nxrt_session::DeviceBindingOutputs;

pub(crate) struct Staged {
    outputs: DeviceBindingOutputs,
    version: past_state::NativePastVersion,
    seed: TokenId,
    params: Option<DeviceSampleParams>,
    presence: Option<(Vec<TokenId>, f32)>,
    vocab: usize,
    base: usize,
}

#[derive(Default)]
pub(in super::super) struct Cache {
    profile: Option<Profile>,
}

struct Profile {
    policy: Option<Categorical>,
    presence_slots: usize,
    stops: Vec<TokenId>,
    session: Option<InferenceSession>,
}
const PREFIX: &str = "__nxrt_next_";

pub(in super::super) fn pair(
    g: &mut Graph,
    token: &str,
    states: &HashMap<String, String>,
    changing: &[&str],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        g.subgraphs().is_empty()
            && g.sparse_initializers().is_empty()
            && !g
                .values()
                .values()
                .any(|v| v.name.as_deref().is_some_and(|n| n.starts_with(PREFIX))),
        "window needs flat value bindings"
    );
    let mut outputs = g.outputs().to_vec();
    let count = outputs.pop().context("missing publication bound")?;
    let feedback = outputs.pop().context("missing safe token")?;
    g.set_outputs(outputs.clone());
    let order = g.topological_order()?;
    let by_name = |ids: &[ValueId], name: &str| {
        ids.iter()
            .copied()
            .find(|&id| g.value(id).name.as_deref() == Some(name))
            .with_context(|| format!("missing loop port {name}"))
    };
    let seed = by_name(g.inputs(), token)?;

    let mut map = HashMap::new();
    for (output, input) in states {
        let src = by_name(g.inputs(), input)?;
        let dst = by_name(&outputs, output)?;
        anyhow::ensure!(
            g.value(src).tensor_dtype() == g.value(dst).tensor_dtype()
                && nxrt_ir::as_static_shape(g.value(src).shape()).is_some()
                && g.value(src).shape() == g.value(dst).shape(),
            "state needs identical fixed geometry"
        );
        map.insert(src, dst);
    }
    map.insert(seed, feedback);
    for id in g.inputs().to_vec() {
        if map.contains_key(&id) {
            continue;
        }
        let v = g.value(id);
        let name = v.name.as_deref().context("unnamed loop input")?;
        let next = if name == RECENT {
            feedback
        } else if changing.contains(&name) || name == DRAW {
            let input =
                g.create_named_value(format!("{PREFIX}{name}"), v.dtype(), v.shape().to_vec());
            g.add_input(input);
            input
        } else {
            id
        };
        map.insert(id, next);
    }
    for &id in g.initializers().keys() {
        map.insert(id, id);
    }
    for id in order {
        let mut n = g.node(id).clone();
        let args = n
            .inputs()
            .iter()
            .map(|x| {
                x.map(|v| map.get(&v).copied().context("missing window edge"))
                    .transpose()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        for v in n.output_values() {
            let meta = g.value(v);
            let name = if outputs.contains(&v) {
                format!(
                    "{PREFIX}{}",
                    meta.name.as_deref().context("unnamed window output")?
                )
            } else {
                format!("{PREFIX}tmp_{}", v.0)
            };
            let dst = g.create_named_value(
                name,
                meta.tensor_dtype().context("expected tensor")?,
                meta.shape().to_vec(),
            );
            map.insert(v, dst);
        }
        let out = n.outputs().iter().map(|x| x.map(|v| map[&v])).collect();
        n.name.clear();
        n.set_inputs(args);
        n.set_outputs(out);
        g.insert_node(n);
    }
    let mut all = outputs.clone();
    for id in outputs {
        all.push(*map.get(&id).context("unbound window output")?);
    }
    all.push(count);
    g.set_outputs(all);
    Ok(())
}

impl NativeDecodeSession {
    fn install_window(
        &mut self,
        seed: TokenId,
        vocab: usize,
        outputs: DeviceBindingOutputs,
    ) -> anyhow::Result<TokenId> {
        self.with_host_past(|decoder, previous, undo| {
            let result = decoder.decode_cpu_step(
                &[seed],
                decoder.current_len,
                NativeCpuSelection::Selected(vocab),
                &[],
                NativeCpuForwardPurpose::Generation,
                previous,
                undo,
                Some(outputs),
            )?;
            let NativeCpuDecodeResult::Token(token) = result else {
                bail!("window omitted token")
            };
            Ok(token)
        })
    }
}

impl NativeLoopAdapter<'_> {
    pub(in super::super) fn advance_window(
        &mut self,
        params: Option<&DeviceSampleParams>,
        preview: &crate::sampling::SamplingRng,
        options: &crate::config::GenerateOptions,
        remaining: usize,
        history: Option<&[TokenId]>,
    ) -> anyhow::Result<Option<TokenId>> {
        let s = &mut *self.session;
        let [seed] = self.state.pending_tokens.as_slice() else {
            return Ok(None);
        };
        let seed = *seed;
        let base = s.current_len;
        if let Some(staged) = self.state.staged.take()
            && base == staged.base
            && seed == staged.seed
            && staged.version.matches(&s.past)
            && params.copied() == staged.params
            && staged
                .presence
                .as_ref()
                .map(|(ids, penalty)| (ids.as_slice(), *penalty))
                == history.map(|ids| (ids, options.presence_penalty))
        {
            drop(staged.version);
            return s
                .install_window(seed, staged.vocab, staged.outputs)
                .map(Some);
        }
        if remaining < 2
            || super::super::backend::device_token_loop_k_from_env() < 2
            || self.resident.is_some()
            || !s.standalone_token_decoder
            || !s.uses_shared_outputs()
            || s.cpu_kv.is_some()
            || s.cuda.is_some()
            || s.fixed_pipeline.is_some()
            || s.has_request_static_inputs()
            || s.has_resident_plan()
            || s.prefix_window.is_some()
            || !s.compact_gqa.is_empty()
            || s.check_fixed_attention_context(base, 2).is_err()
            || s.past.is_empty()
            || s.device_sampler.is_none()
            || s.semantic_payload_scope.is_none()
            || s.step_inputs.iter().any(|v| {
                !matches!(
                    v.source,
                    NativeStepInputSource::TokenIds
                        | NativeStepInputSource::PositionIds
                        | NativeStepInputSource::LogitsIndices
                        | NativeStepInputSource::CacheValidLength
                        | NativeStepInputSource::CacheWriteStart
                        | NativeStepInputSource::ValidTokens
                )
            })
        {
            return Ok(None);
        }
        let Some(meta) = s
            .session
            .outputs()
            .iter()
            .find(|v| v.name == s.logits && v.dtype == DataType::Float32)
        else {
            return Ok(None);
        };
        let [nxrt_ir::Dim::Static(1), _, nxrt_ir::Dim::Static(vocab)] = meta.shape.as_slice()
        else {
            return Ok(None);
        };
        let vocab = *vocab;
        let presence_slots = if let Some(ids) = history {
            if ids.last() != Some(&seed)
                || seed as usize >= vocab
                || ids.len() >= Plan::PREFIX_CAPACITY
                || options.top_k >= vocab
            {
                return Ok(None);
            }
            vocab.min(Plan::PREFIX_CAPACITY)
        } else {
            0
        };
        let policy = params.map(|p| Categorical {
            temperature: p.temperature,
            temperature_last: p.temperature_last,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
        });
        let Some(token) = s
            .step_input_name(NativeStepInputSource::TokenIds)
            .map(str::to_owned)
        else {
            return Ok(None);
        };
        let changing = s
            .step_inputs
            .iter()
            .filter(|v| {
                matches!(
                    v.source,
                    NativeStepInputSource::PositionIds
                        | NativeStepInputSource::CacheValidLength
                        | NativeStepInputSource::CacheWriteStart
                )
            })
            .map(|v| v.name.clone())
            .collect::<Vec<_>>();
        let sampler = s.device_sampler.as_mut().unwrap();
        let Some(source) = &sampler.source else {
            return Ok(None);
        };
        let cache = sampler
            .window
            .get_mut()
            .map_err(|_| anyhow::anyhow!("window cache poisoned"))?;
        let mut stops = Vec::new();
        if options.stop_on_eos {
            if options.eos_token_ids.len() > 15 {
                return Ok(None);
            }
            stops.extend(options.eos_token_id);
            stops.extend(options.eos_token_ids.iter().copied());
        }
        if !cache.profile.as_ref().is_some_and(|p| {
            p.policy == policy && p.stops == stops && p.presence_slots == presence_slots
        }) {
            let build = || -> anyhow::Result<InferenceSession> {
                let mut g = source.graph().clone();
                append(
                    &mut g,
                    &s.logits,
                    &window_graph(vocab, policy, Some(&stops), presence_slots)?,
                )?;
                pair(
                    &mut g,
                    &token,
                    &s.present_to_past,
                    &changing.iter().map(String::as_str).collect::<Vec<_>>(),
                )?;
                let compiled = source.builder(g).build()?;
                anyhow::ensure!(
                    compiled.execution_provider_fallback_report().is_none()
                        && compiled
                            .whole_native_graph()
                            .is_some_and(|g| g.num_nodes() == 1
                                && g.nodes()
                                    .values()
                                    .all(nxrt_session::plugin_interop::is_plugin_fused_node)),
                    "window declined"
                );
                let n = s.session.outputs().len();
                anyhow::ensure!(
                    compiled.outputs().len() == n * 2 + 1
                        && compiled.outputs()[..2 * n]
                            .iter()
                            .enumerate()
                            .all(|(i, v)| {
                                let name = &s.session.outputs()[i % n].name;
                                let orig = if *name == s.logits {
                                    TOKEN
                                } else {
                                    name.as_str()
                                };
                                if i < n {
                                    v.name == orig
                                } else {
                                    v.name.strip_prefix(PREFIX) == Some(orig)
                                }
                            }),
                    "unexpected window port order"
                );
                Ok(compiled)
            };
            let session = build()
                .map_err(|e| tracing::debug!(%e,"provider declined two-step graph"))
                .ok();
            cache.profile = Some(Profile {
                policy,
                presence_slots,
                stops,
                session,
            });
        }
        if cache
            .profile
            .as_ref()
            .and_then(|p| p.session.as_ref())
            .is_none()
        {
            return Ok(None);
        }
        s.past.require_host_completion()?;
        let mut owned =
            s.prepare_cpu_step_inputs_with_cache(&[seed], 1, base, base + 1, &[], true, false)?;
        let extra =
            s.prepare_cpu_step_inputs_with_cache(&[seed], 1, base + 1, base + 2, &[], true, false)?;
        for (name, t) in extra {
            if changing.contains(&name) {
                owned.push((format!("{PREFIX}{name}"), t));
            }
        }
        let next = params.map(|p| DeviceSampleParams {
            rng_value: preview.clone().value_for(options),
            ..*p
        });
        if let (Some(p), Some(q)) = (params, next) {
            owned.push((
                DRAW.to_owned(),
                Tensor::from_f32(&[1, 1, 1], &[p.rng_value])?,
            ));
            owned.push((
                format!("{PREFIX}{DRAW}"),
                Tensor::from_f32(&[1, 1, 1], &[q.rng_value])?,
            ));
        }
        if let Some(ids) = history {
            // Both rows see the same prefix. The first row repeats its last
            // ID, the second adds the safe feedback ID. Counts are tested
            // for membership so neither duplicates nor padding change it.
            let plan = Plan {
                rows: 1,
                vocab,
                presence_slots,
                policy,
            };
            for (name, t) in plan.prefix_feeds(ids, options.presence_penalty, true)? {
                owned.push((name.to_owned(), t));
            }
            owned.push((
                RECENT.to_owned(),
                Tensor::from_i64(&[1, 1], &[i64::from(seed)])?,
            ));
        }
        s.release_step_transient_buffers();
        let mut feeds = owned
            .iter()
            .map(|(name, t)| (name.as_str(), t))
            .collect::<Vec<_>>();
        for name in &s.kv_inputs {
            let t = s.past.get(name).context("missing staged state")?;
            feeds.push((name.as_str(), &***t));
        }
        let profile = s
            .device_sampler
            .as_mut()
            .and_then(|sampler| sampler.window.get_mut().ok())
            .and_then(|cache| cache.profile.as_mut())
            .and_then(|p| p.session.as_mut())
            .context("device window lost its prepared session")?;
        let mut outputs = NativeDecodeSession::run_with_shared_state(
            profile,
            &feeds,
            s.shared_state_allocator.as_ref().unwrap(),
            s.semantic_payload_scope
                .as_ref()
                .context("window needs a memory scope")?,
            |name| {
                s.present_to_past
                    .get(name.strip_prefix(PREFIX).unwrap_or(name))
                    .and_then(|past| s.state_bindings.get(past))
            },
            &s.state_bindings,
            &s.logits,
            None,
            1,
            1,
            base + 1,
            s.shared_state_pool.as_ref(),
            &mut [],
            &[],
            None,
        )?;
        let count = outputs
            .pop()
            .flatten()
            .context("window omitted publication bound")?;
        anyhow::ensure!(
            count.dtype == DataType::Int64 && count.shape == [1, 1, 1],
            "invalid publication bound type"
        );
        let count = count.to_vec_i64()[0];
        anyhow::ensure!(matches!(count, 1 | 2), "invalid device publication bound");
        let tail = outputs.split_off(s.session.outputs().len());
        let first = s.install_window(seed, vocab, outputs)?;
        if count == 2
            && let Some(version) = s.past.version()
        {
            self.state.staged = Some(Box::new(Staged {
                outputs: tail,
                version,
                seed: first,
                params: next,
                presence: history.map(|ids| {
                    let mut expected = ids.to_vec();
                    expected.push(first);
                    (expected, options.presence_penalty)
                }),
                vocab,
                base: base + 1,
            }));
        }
        Ok(Some(first))
    }
}
