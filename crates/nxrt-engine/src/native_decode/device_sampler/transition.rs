//! Bind selection or verification directly to the forward's terminal score edge.
use super::super::cpu::NativeCpuSelection;
use super::verify::Prefix;
use super::*;
use crate::native_speculative::dynamic_k::DynamicDraftWidth;
use nxrt_ir::{Attribute, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Input, Limits},
    nn::sampling::{self, Categorical},
};

pub(in super::super) const RECENT: &str = "__nxrt_selection_recent";
pub(in super::super) const DRAW: &str = "__nxrt_selection_draw";
pub(in super::super) const TOKEN: &str = "__nxrt_selection_id";

#[derive(Default)]
pub(super) struct Cache {
    priming: Option<Option<(InferenceSession, Vec<usize>)>>,
    profiles: Vec<(super::verify::Plan, Option<InferenceSession>)>,
}

impl Cache {
    fn get_or_compile(
        &mut self,
        plan: super::verify::Plan,
        compile: impl FnOnce() -> Option<InferenceSession>,
    ) -> Option<&mut InferenceSession> {
        if let Some(slot) = self.profiles.iter().position(|(p, _)| *p == plan) {
            return self.profiles[slot].1.as_mut();
        }
        let compiled = compile();
        // A plain cooldown step must not evict an adaptive verification width.
        if self.profiles.len() == DynamicDraftWidth::MAX_RUNGS + 1 {
            self.profiles.remove(0);
        }
        self.profiles.push((plan, compiled));
        self.profiles.last_mut()?.1.as_mut()
    }
}

pub(in super::super) fn selector(
    vocab: usize,
    policy: Option<Categorical>,
) -> anyhow::Result<Graph> {
    selection_graph(vocab, policy, None)
}

pub(in super::super) fn selection_graph(
    vocab: usize,
    policy: Option<Categorical>,
    stops: Option<&[TokenId]>,
) -> anyhow::Result<Graph> {
    window_graph(vocab, policy, stops, Prefix::Disabled)
}

pub(in super::super) fn window_graph(
    vocab: usize,
    policy: Option<Categorical>,
    stops: Option<&[TokenId]>,
    prefix_profile: Prefix,
) -> anyhow::Result<Graph> {
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 96,
        max_inline_bytes: 4096,
    });
    let x = b.input("scores", DataType::Float32, static_shape([1, 1, vocab]))?;
    let x = if prefix_profile != Prefix::Disabled {
        let recent = b.input(RECENT, DataType::Int64, static_shape([1, 1]))?;
        let scores = b.ops().reshape_to(&x, &[1, vocab as i64])?;
        let plan = super::verify::Plan {
            rows: 1,
            vocab,
            prefix_profile,
            policy,
        };
        let adjusted = plan.connected_presence(&mut b, &scores, &recent)?;
        b.ops().reshape_to(&adjusted, &[1, 1, vocab as i64])?
    } else {
        x
    };
    let id = if let Some(policy) = policy {
        let draw = b.input(DRAW, DataType::Float32, static_shape([1, 1, 1]))?;
        policy.add_to(&mut b.ops(), &x, &draw)?
    } else {
        sampling::greedy(&mut b.ops(), &x)?
    };
    let mut op = b.ops();
    let valid = finite(&mut op, &x)?;
    let checked = op.onnx(
        "Where",
        &[(&valid).into(), (&id).into(), Input::I64(-1)],
        &[],
    )?;
    let control = if let Some(stops) = stops {
        // Compare integer IDs before casting the boolean mask. The last
        // axis is singleton for both greedy and categorical selection.
        let active = match stops {
            [] => valid,
            [stop] => {
                let end = op.onnx("Equal", &[(&id).into(), Input::I64(i64::from(*stop))], &[])?;
                let continuing = op.unary("Not", &end)?;
                op.onnx("And", &[(&valid).into(), (&continuing).into()], &[])?
            }
            stops => {
                let ids: Vec<_> = stops.iter().copied().map(i64::from).collect();
                let hits = op.onnx("Equal", &[(&id).into(), Input::Ints(&ids)], &[])?;
                let continuing = none_in_row(&mut op, &hits)?;
                op.onnx("And", &[(&valid).into(), (&continuing).into()], &[])?
            }
        };
        // Inactive work still executes in a statically expanded graph. Feed
        // a valid index, never an invalid score sentinel or an EOS-only id.
        let safe = op.onnx(
            "Where",
            &[(&active).into(), (&id).into(), Input::I64(0)],
            &[],
        )?;
        let feedback = op.reshape_to(&safe, &[1, 1])?;
        let count = op.onnx(
            "Where",
            &[(&active).into(), Input::I64(2), Input::I64(1)],
            &[],
        )?;
        Some((feedback, count))
    } else {
        None
    };
    b.output(TOKEN, &checked)?;
    if let Some((feedback, count)) = control {
        b.output("__nxrt_selection_feedback", &feedback)?;
        b.output("__nxrt_selection_count", &count)?;
    }
    Ok(b.finish()?)
}

pub(super) fn finite(
    op: &mut nxrt_mobius::builder::OpBuilder<'_>,
    x: &nxrt_mobius::builder::Value,
) -> anyhow::Result<nxrt_mobius::builder::Value> {
    let mag = op.unary("Abs", x)?;
    let finite = op.onnx("LessOrEqual", &[(&mag).into(), Input::F32(f32::MAX)], &[])?;
    let invalid = op.unary("Not", &finite)?;
    none_in_row(op, &invalid)
}

fn none_in_row(
    op: &mut nxrt_mobius::builder::OpBuilder<'_>,
    mask: &nxrt_mobius::builder::Value,
) -> anyhow::Result<nxrt_mobius::builder::Value> {
    let flags = op.cast(mask, DataType::Float32)?;
    let any = op.onnx(
        "ReduceMax",
        &[(&flags).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let valid = op.onnx("Equal", &[(&any).into(), Input::F32(0.)], &[])?;
    Ok(valid)
}

pub(in super::super) fn append(g: &mut Graph, port: &str, tail: &Graph) -> anyhow::Result<()> {
    let slot = g
        .outputs()
        .iter()
        .position(|&id| g.value(id).name.as_deref() == Some(port))
        .context("decoder scores are not a graph output")?;
    let scores = g.outputs()[slot];
    let mut map = std::collections::HashMap::from([(tail.inputs()[0], scores)]);
    anyhow::ensure!(
        g.opset_import("") == tail.opset_import("")
            && !g.values().values().any(|v| v
                .name
                .as_deref()
                .is_some_and(|n| n.starts_with("__nxrt_selection_"))),
        "cannot attach selection to this graph version or namespace"
    );
    for (id, v) in tail.values().iter() {
        if map.contains_key(&id) {
            continue;
        }
        let name = if tail.inputs().contains(&id) {
            let name = v.name.as_deref().context("missing sampler input name")?;
            name.to_owned()
        } else if id == tail.outputs()[0] {
            TOKEN.to_string()
        } else {
            format!("__nxrt_selection_{}", id.0)
        };
        let dst = g.create_named_value(name, v.dtype(), v.shape().to_vec());
        if let Some(w) = tail.initializers().get(&id) {
            g.set_initializer(dst, w.clone());
        }
        if tail.inputs().contains(&id) {
            g.add_input(dst);
        }
        map.insert(id, dst);
    }
    for id in tail.topological_order()? {
        let op = tail.node(id);
        let args = op.inputs().iter().map(|v| v.map(|x| map[&x])).collect();
        let outs = op.output_values().map(|x| map[&x]).collect();
        let mut n = Node::new(NodeId(0), op.op_type.clone(), args, outs);
        n.attributes = op.attributes.clone();
        n.version = op.version;
        g.insert_node(n);
    }
    let mut outputs = g.outputs().to_vec();
    outputs[slot] = map[&tail.outputs()[0]];
    outputs.extend(tail.outputs().iter().skip(1).map(|v| map[v]));
    g.set_outputs(outputs);
    Ok(())
}

impl DeviceLogitsSampler {
    /// Specialize the existing model for cache updates only. The normal
    /// optimizer removes branches that cannot reach a state output.
    pub(in super::super) fn priming_profile(
        &mut self,
        session: &InferenceSession,
        is_state: impl Fn(&str) -> bool,
    ) -> Option<&mut (InferenceSession, Vec<usize>)> {
        let source = self.source.as_ref()?;
        let cache = self.transition.get_mut().ok()?;
        cache
            .priming
            .get_or_insert_with(|| {
                let slots: Vec<_> = session
                    .outputs()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, o)| is_state(&o.name).then_some(i))
                    .collect();
                if slots.is_empty() || slots.len() == session.outputs().len() {
                    return None;
                }
                let mut graph = source.graph().clone();
                let outputs = graph
                    .outputs()
                    .iter()
                    .copied()
                    .filter(|&id| graph.value(id).name.as_deref().is_some_and(&is_state))
                    .collect();
                graph.set_outputs(outputs);
                let s = source
                    .builder(graph)
                    .build()
                    .map_err(|err| {
                        tracing::debug!(%err, "provider declined cache priming graph");
                    })
                    .ok()?;
                if s.execution_provider_fallback_report().is_some()
                    || !s.whole_native_graph().is_some_and(|g| {
                        g.num_nodes() == 1
                            && g.nodes()
                                .values()
                                .all(nxrt_session::plugin_interop::is_plugin_fused_node)
                    })
                    || s.outputs().len() != slots.len()
                    || !s.outputs().iter().zip(&slots).all(|(o, &i)| {
                        let expected = &session.outputs()[i];
                        o.name == expected.name
                            && o.dtype == expected.dtype
                            && o.shape == expected.shape
                    })
                {
                    return None;
                }
                Some((s, slots))
            })
            .as_mut()
    }
}

fn compile(
    source: &nxrt_session::ProfileSource,
    session: &InferenceSession,
    port: &str,
    plan: super::verify::Plan,
) -> anyhow::Result<InferenceSession> {
    let mut graph = source.graph().clone();
    let tail = if plan.rows > 1 || plan.prefix_profile != Prefix::Disabled {
        plan.joined()?
    } else {
        selector(plan.vocab, plan.policy)?
    };
    append(&mut graph, port, &tail)?;
    let s = source.builder(graph).build()?;
    anyhow::ensure!(
        s.execution_provider_fallback_report().is_none()
            && s.whole_native_graph().is_some_and(|g| g.num_nodes() == 1
                && g.nodes()
                    .values()
                    .all(nxrt_session::plugin_interop::is_plugin_fused_node)),
        "provider declined joined graph"
    );
    anyhow::ensure!(
        s.outputs().len() == session.outputs().len()
            && s.outputs()
                .iter()
                .zip(session.outputs())
                .all(|(a, b)| if b.name == port {
                    a.name == TOKEN && a.dtype == DataType::Int64
                } else {
                    a.name == b.name && a.dtype == b.dtype
                }),
        "transition output order changed"
    );
    Ok(s)
}

use crate::{config::GenerateOptions, sampling::SamplingRng};

pub(in super::super) struct Draft<'a> {
    tokens: &'a [TokenId],
    history: Option<&'a [TokenId]>,
    options: &'a GenerateOptions,
    temperature_last: bool,
    rng: &'a SamplingRng,
}

impl<'a> Draft<'a> {
    // A single target sample is the bonus row with no proposals. The ordinary
    // verifier draws once and returns a zero-length accepted prefix.
    pub(in super::super) fn single(
        history: &'a [TokenId],
        options: &'a GenerateOptions,
        temperature_last: bool,
        rng: &'a SamplingRng,
    ) -> Self {
        Self {
            history: Some(history),
            tokens: &[],
            options,
            temperature_last,
            rng,
        }
    }
}

type BoundSelection<'a> = (
    &'a mut InferenceSession,
    NativeCpuSelection<'static>,
    Vec<(&'static str, Tensor)>,
);

impl DeviceLogitsSampler {
    pub(in super::super) fn transition<'a>(
        &'a mut self,
        session: &InferenceSession,
        port: &str,
        selection: NativeCpuSelection<'_>,
        rows: usize,
        admits: impl FnOnce(&InferenceSession) -> bool,
    ) -> anyhow::Result<Option<BoundSelection<'a>>> {
        let Some(source) = &self.source else {
            return Ok(None);
        };
        let Some(meta) = session
            .outputs()
            .iter()
            .find(|o| o.name == port && o.dtype == DataType::Float32)
        else {
            return Ok(None);
        };
        let [Dim::Static(1), _, Dim::Static(vocab)] = meta.shape.as_slice() else {
            return Ok(None);
        };
        let (policy, draw) = match selection {
            NativeCpuSelection::Greedy if rows == 1 => (None, None),
            NativeCpuSelection::Sampled(p) if rows == 1 => (
                Some(Categorical {
                    temperature: p.temperature,
                    temperature_last: p.temperature_last,
                    top_k: p.top_k,
                    top_p: p.top_p,
                    min_p: p.min_p,
                }),
                Some(p.rng_value),
            ),
            NativeCpuSelection::Verify(d)
                if (rows > 1 || d.history.is_some()) && d.tokens.len() + 1 == rows =>
            {
                let p = d.options;
                if p.selects_greedily() {
                    (None, None)
                } else if p.top_k > 0 && p.top_k < *vocab {
                    (
                        Some(Categorical {
                            temperature: p.temperature,
                            temperature_last: d.temperature_last,
                            top_k: p.top_k,
                            top_p: p.top_p,
                            min_p: p.min_p,
                        }),
                        None,
                    )
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };
        let cache = self
            .transition
            .get_mut()
            .map_err(|_| anyhow::anyhow!("transition lock poisoned"))?;
        let mut prefix_profile = Prefix::Disabled;
        if let NativeCpuSelection::Verify(d) = selection
            && let Some(history) = d.history
        {
            prefix_profile = Prefix::for_len(*vocab, history.len().saturating_add(d.tokens.len()));
            if prefix_profile == Prefix::Dense && d.tokens.iter().any(|&id| id as usize >= *vocab) {
                return Ok(None);
            }
        }
        let plan = super::verify::Plan {
            rows,
            vocab: *vocab,
            prefix_profile,
            policy,
        };
        let Some(s) = cache.get_or_compile(plan, || {
            compile(source, session, port, plan)
                .and_then(|s| {
                    anyhow::ensure!(
                        admits(&s),
                        "provider did not reauthorize state aliases on the selection profile"
                    );
                    Ok(s)
                })
                .map_err(|err| tracing::debug!(%err,"provider declined joined selection"))
                .ok()
        }) else {
            return Ok(None);
        };
        let mut args = Vec::new();
        let result = if let NativeCpuSelection::Verify(d) = selection {
            args = plan.feeds(d.tokens, d.options, d.rng)?;
            if let Some(history) = d.history {
                args.extend(plan.presence_feeds(history, d.tokens, d.options.presence_penalty)?);
            }
            NativeCpuSelection::Verified {
                vocab: *vocab,
                rows,
            }
        } else {
            if let Some(draw) = draw {
                args.push((DRAW, Tensor::from_f32(&[1, 1, 1], &[draw])?));
            }
            NativeCpuSelection::Selected(*vocab)
        };
        Ok(Some((s, result, args)))
    }
}

impl super::super::NativeDecodeSession {
    pub(crate) fn verify_forward(
        &mut self,
        batch: &[TokenId],
        base: usize,
        options: &GenerateOptions,
        chain: &crate::ProcessorChain,
        history: &[TokenId],
        rng: &SamplingRng,
    ) -> anyhow::Result<super::super::cpu::NativeCpuDecodeResult> {
        use super::super::cpu::{NativeCpuDecodeResult, NativeCpuForwardPurpose};
        if !(2..=12).contains(&batch.len())
            || self.current_len != base
            || self.device_sampler.is_none()
            || self.cpu_kv.is_some()
            || self.cuda.is_some()
            || self.prefill_chunk_size.is_some()
            || self.has_resident_plan()
            || self.route_prefill(batch.len())
            || chain.has_dynamic_passthrough()
        {
            return self
                .decode_verify(batch, base)
                .map(NativeCpuDecodeResult::Logits);
        }
        self.check_fixed_attention_context(base, batch.len())?;
        let order = crate::processors::verification_presence_order(chain, options);
        let draft = Draft {
            history: order.map(|_| history),
            tokens: &batch[1..],
            options,
            temperature_last: order
                .or_else(|| crate::processors::device_portable_temperature_last(chain))
                .unwrap_or(false),
            rng,
        };
        self.decode_cpu_with_selection(
            batch,
            base,
            NativeCpuSelection::Verify(&draft),
            &[],
            NativeCpuForwardPurpose::Generation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cooldown_keeps_all_verifier_profiles_and_bounds_other_policies() {
        let mut cache = Cache::default();
        let mut misses = 0;
        let mut probe = |rows, vocab| {
            let plan = super::super::verify::Plan {
                rows,
                vocab,
                prefix_profile: Prefix::Disabled,
                policy: None,
            };
            // Declined profiles follow the same cache path without a device.
            assert!(
                cache
                    .get_or_compile(plan, || {
                        misses += 1;
                        None
                    })
                    .is_none()
            );
            misses
        };
        for (i, rows) in [4, 5, 2, 1].into_iter().enumerate() {
            assert_eq!(probe(rows, 32), i + 1);
        }
        for rows in [4, 5, 2, 1] {
            assert_eq!(probe(rows, 32), 4);
        }
        assert_eq!(probe(4, 64), 5);
        assert_eq!(probe(4, 32), 6);
    }

    fn check(prepare: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
        let policy = Categorical {
            temperature: 0.75,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            temperature_last: true,
        };
        crate::native_decode::connected::check(&prepare)?;
        for mode in [None, Some(Categorical { top_k: 1, ..policy })] {
            let stops = [5, 0, 5, 6, 1, 4];
            let mut session = prepare(selection_graph(8, mode, Some(&stops))?)?;
            let draw = Tensor::from_f32(&[1, 1, 1], &[0.5])?;
            for (winner, invalid) in [(5, false), (0, false), (4, false), (7, false), (7, true)] {
                let mut scores = [0.; 8];
                scores[winner] = 10.;
                if invalid {
                    scores[2] = f32::INFINITY;
                }
                let x = Tensor::from_f32(&[1, 1, 8], &scores)?;
                let mut feeds = vec![("scores", &x)];
                if mode.is_some() {
                    feeds.push((DRAW, &draw));
                }
                let result = session.run(&feeds)?;
                let id = winner as i64;
                let stopped = invalid || stops.contains(&(winner as TokenId));
                assert_eq!(result[0].to_vec_i64(), [if invalid { -1 } else { id }]);
                assert_eq!(result[1].to_vec_i64(), [if stopped { 0 } else { id }]);
                assert_eq!(result[2].to_vec_i64(), [if stopped { 1 } else { 2 }]);
            }
        }
        for mode in [None, Some(policy)] {
            let mut b = GraphBuilder::new(Limits {
                max_nodes: 12,
                max_inline_bytes: 128,
            });
            let seed = b.input("seed", DataType::Int64, static_shape([1, 1]))?;
            let past = b.input("past", DataType::Float32, static_shape([1, 1]))?;
            let bins = b.input("bins", DataType::Float32, static_shape([1, 1, 8]))?;
            let mut op = b.ops();
            let seed = op.cast(&seed, DataType::Float32)?;
            let present = op.add(&past, &seed)?;
            let distance = op.sub(&bins, &present)?;
            let distance = op.unary("Abs", &distance)?;
            let scores = op.unary("Neg", &distance)?;
            b.output("logits", &scores)?;
            b.output("present", &present)?;
            let mut graph = b.finish()?;
            for prefix_profile in [Prefix::Sparse(8), Prefix::Dense]
                .into_iter()
                .filter(|_| mode.is_some())
            {
                let plan = super::super::verify::Plan {
                    rows: 1,
                    prefix_profile,
                    vocab: 8,
                    policy: Some(Categorical { top_k: 1, ..policy }),
                };
                let mut paired = graph.clone();
                append(
                    &mut paired,
                    "logits",
                    &window_graph(8, plan.policy, Some(&[4]), plan.prefix_profile)?,
                )?;
                crate::native_decode::cpu::window::pair(
                    &mut paired,
                    "seed",
                    &[("present".into(), "past".into())].into(),
                    &[],
                )?;
                let mut session = prepare(paired)?;
                let draw = Tensor::from_f32(&[1, 1, 1], &[0.5])?;
                let past = Tensor::from_f32(&[1, 1], &[2.])?;
                // The first selection is 3. At the next position it loses
                // to 5 only if the feedback ID is counted. When already
                // present it must not pay a second penalty.
                for (history, alternative, expected) in [(vec![1, 1], 8., 5), (vec![3, 1], 9.5, 3)]
                {
                    let seed = Tensor::from_i64(&[1, 1], &[1])?;
                    let bins = Tensor::from_f32(
                        &[1, 1, 8],
                        &[99., 99., 99., 4.5, 99., alternative, 99., 99.],
                    )?;
                    let feeds = plan.prefix_feeds(&history, 1.5, true)?;
                    let mut inputs = vec![
                        ("seed", &seed),
                        ("past", &past),
                        ("bins", &bins),
                        (RECENT, &seed),
                        (DRAW, &draw),
                        ("__nxrt_next___nxrt_selection_draw", &draw),
                    ];
                    inputs.extend(feeds.iter().map(|(name, t)| (*name, t)));
                    let outputs = session.run(&inputs)?;
                    assert_eq!(outputs[0].to_vec_i64(), [3]);
                    assert_eq!(outputs[2].to_vec_i64(), [expected]);
                    assert_eq!(outputs[4].to_vec_i64(), [2]);

                    let eos =
                        Tensor::from_f32(&[1, 1, 8], &[99., 99., 99., 99., 3., 99., 99., 99.])?;
                    inputs[2] = ("bins", &eos);
                    let stopped = session.run(&inputs)?;
                    assert_eq!(stopped[0].to_vec_i64(), [4]);
                    assert_eq!(stopped[4].to_vec_i64(), [1]);
                }
            }
            append(
                &mut graph,
                "logits",
                &selection_graph(8, mode, Some(&[1, 4]))?,
            )?;
            crate::native_decode::cpu::window::pair(
                &mut graph,
                "seed",
                &[("present".into(), "past".into())].into(),
                &[],
            )?;
            let mut session = prepare(graph)?;
            let seed = Tensor::from_i64(&[1, 1], &[1])?;
            let past = Tensor::from_f32(&[1, 1], &[2.])?;
            let bins = Tensor::from_f32(&[1, 1, 8], &[0., 1., 2., 3., 4., 5., 6., 7.])?;
            let draw = Tensor::from_f32(&[1, 1, 1], &[0.5])?;
            let mut inputs = vec![("seed", &seed), ("past", &past), ("bins", &bins)];
            if mode.is_some() {
                inputs.extend([(DRAW, &draw), ("__nxrt_next___nxrt_selection_draw", &draw)]);
            }
            let outputs = session.run(&inputs)?;
            assert_eq!(outputs[0].to_vec_i64(), [3]);
            assert_eq!(outputs[1].to_vec_f32(), [3.]);
            assert_eq!(outputs[2].to_vec_i64(), [6]);
            assert_eq!(outputs[3].to_vec_f32(), [6.]);
            assert_eq!(outputs[4].to_vec_i64(), [2]);
            let eos = Tensor::from_i64(&[1, 1], &[2])?;
            inputs[0] = ("seed", &eos);
            let outputs = session.run(&inputs)?;
            assert_eq!(outputs[0].to_vec_i64(), [4]);
            assert_eq!(outputs[4].to_vec_i64(), [1]);
        }
        for p in [None, Some(policy)] {
            let mut b = GraphBuilder::new(Limits {
                max_nodes: 8,
                max_inline_bytes: 1024,
            });
            let x = b.input("x", DataType::Float32, static_shape([1, 1, 8192]))?;
            let scores = b.ops().unary("Neg", &x)?;
            b.output("logits", &scores)?;
            let mut g = b.finish()?;
            append(&mut g, "logits", &selector(8192, p)?)?;
            let mut session = prepare(g)?;
            for (probe, expected) in [
                (0., 8100),
                (f32::INFINITY, -1),
                (f32::NEG_INFINITY, -1),
                (f32::NAN, -1),
            ] {
                let mut values = vec![0.; 8192];
                values[8100] = -100.;
                values[3456] = probe;
                let t = Tensor::from_f32(&[1, 1, 8192], &values)?;
                let draw = Tensor::from_f32(&[1, 1, 1], &[0.8])?;
                let mut args = vec![("x", &t)];
                if p.is_some() {
                    args.push((DRAW, &draw));
                }
                assert_eq!(
                    session.run(&args)?[0].to_vec_i64(),
                    [expected],
                    "{p:?} {probe}"
                );
            }
        }
        // Ordinary sampling is a verifier with the bonus row only. A
        // repeated history ID loses exactly once, then wins at a smaller penalty.
        for prefix_profile in [Prefix::Sparse(8), Prefix::Dense] {
            let single = super::super::verify::Plan {
                rows: 1,
                prefix_profile,
                vocab: 32,
                policy: Some(Categorical { top_k: 1, ..policy }),
            };
            let mut session = prepare(single.joined()?)?;
            let mut values = [0.; 32];
            values[0] = 3.;
            values[5] = 2.;
            let scores = Tensor::from_f32(&[1, 1, 32], &values)?;
            for (penalty, expected) in [(1.5, 5), (0.75, 0)] {
                let options = GenerateOptions {
                    greedy: false,
                    temperature: 0.75,
                    top_k: 1,
                    ..Default::default()
                };
                let mut args = single.feeds(&[], &options, &SamplingRng::new(Some(42)))?;
                args.extend(single.presence_feeds(&[0, 0, TokenId::MAX], &[], penalty)?);
                let mut feeds = vec![("scores", &scores)];
                feeds.extend(args.iter().map(|(n, t)| (*n, t)));
                assert_eq!(session.run(&feeds)?[0].to_vec_i64(), [0, expected]);
            }
        }
        for (policy, prefix_profile, connected) in [
            (None, Prefix::Disabled, false),
            (Some(policy), Prefix::Disabled, false),
            (
                Some(Categorical { top_k: 1, ..policy }),
                Prefix::Sparse(8),
                false,
            ),
            (
                Some(Categorical { top_k: 1, ..policy }),
                Prefix::Sparse(8),
                true,
            ),
            (
                Some(Categorical { top_k: 1, ..policy }),
                Prefix::for_len(8192, 4096),
                false,
            ),
            (
                Some(Categorical { top_k: 1, ..policy }),
                Prefix::Dense,
                true,
            ),
        ] {
            let plan = super::super::verify::Plan {
                rows: 3,
                prefix_profile,
                vocab: 8192,
                policy,
            };
            let mut b = GraphBuilder::new(Limits {
                max_nodes: 8,
                max_inline_bytes: 1024,
            });
            let x = b.input("x", DataType::Float32, static_shape([1, 3, 8192]))?;
            let scores = b.ops().unary("Neg", &x)?;
            b.output("logits", &scores)?;
            let mut graph = b.finish()?;
            let verification = if connected {
                plan.connected()?
            } else {
                plan.joined()?
            };
            append(&mut graph, "logits", &verification)?;
            let mut session = prepare(graph)?;
            for (draft, count) in [([4, 1], 0), ([0, 4], 1), ([0, 1], 2)] {
                let options = GenerateOptions {
                    greedy: policy.is_none(),
                    temperature: 0.75,
                    top_k: 3,
                    ..Default::default()
                };
                let mut data = vec![0.; 3 * 8192];
                for i in 0..3 {
                    data[i * 8192 + i] = -100.;
                }
                if prefix_profile != Prefix::Disabled {
                    // A previous draft ID wins unless its penalty was applied.
                    // The current candidate would lose to ID 7 if penalized early.
                    for r in 0..3 {
                        data[r * 8192 + r] = -2.;
                        data[r * 8192 + 7] = -1.;
                        data[r * 8192 + 6] = -3.;
                        for i in 0..r {
                            data[r * 8192 + i] = -3.;
                        }
                    }
                }
                let x = Tensor::from_f32(&[1, 3, 8192], &data)?;
                let mut args = plan.feeds(&draft, &options, &SamplingRng::new(Some(42)))?;
                let history = if prefix_profile == Prefix::Dense {
                    vec![6; 4096]
                } else {
                    vec![6, 6]
                };
                if connected {
                    args.extend(plan.connected_presence_feeds(&history, 1.5)?);
                } else if prefix_profile != Prefix::Disabled {
                    args.extend(plan.presence_feeds(&history, &draft, 1.5)?);
                }
                let mut feeds = vec![("x", &x)];
                feeds.extend(args.iter().map(|(n, t)| (*n, t)));
                assert_eq!(session.run(&feeds)?[0].to_vec_i64(), [count, count]);
            }
            if connected {
                // ID zero occurs in padding, history and both proposals. It
                // wins every row with one penalty but loses with two.
                let mut data = vec![0.; 3 * 8192];
                for row in data.chunks_exact_mut(8192) {
                    row[0] = -3.;
                    row[7] = -1.;
                }
                let x = Tensor::from_f32(&[1, 3, 8192], &data)?;
                let options = GenerateOptions {
                    greedy: false,
                    temperature: 0.75,
                    top_k: 1,
                    ..Default::default()
                };
                let mut args = plan.feeds(&[0, 0], &options, &SamplingRng::new(Some(42)))?;
                args.extend(plan.connected_presence_feeds(&[0, 0], 1.5)?);
                let mut feeds = vec![("x", &x)];
                feeds.extend(args.iter().map(|(n, t)| (*n, t)));
                assert_eq!(session.run(&feeds)?[0].to_vec_i64(), [2, 0]);
            }
        }
        Ok(())
    }
    #[test]
    fn stop_list_uses_one_comparison_regardless_of_length() -> anyhow::Result<()> {
        let pair = selection_graph(32, None, Some(&[2, 3]))?;
        let many = selection_graph(32, None, Some(&[7; 16]))?;
        assert_eq!(pair.nodes().len(), many.nodes().len());
        Ok(())
    }

    #[test]
    fn checked_terminal_selection() -> anyhow::Result<()> {
        check(|g| Ok(InferenceSession::from_graph(g)?))
    }

    #[test]
    #[ignore = "requires a Drift Metal plugin"]
    fn metal_terminal_selection() -> anyhow::Result<()> {
        use nxrt_session::plugin_interop::{NativePluginSpec, PluginPlacement};
        use std::sync::Arc;
        let path = std::env::var("NXRT_DRIFT_PLUGIN_PATH")?;
        let (options, _resources) = crate::managed::ManagedLoadOptions::for_host(
            &crate::EngineConfig::default(),
            std::num::NonZeroUsize::MIN,
        )?;
        let spec = NativePluginSpec::host(
            path.into(),
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )?;
        let ep = Arc::new(nxrt_session::PluginExecutionProvider::new(
            spec,
            options.allocator.provider().clone(),
        )?);
        let prepare = |g| -> anyhow::Result<InferenceSession> {
            let session = options
                .resources
                .clone()
                .with_providers(nxrt_session::ExecutionProviderOrder::new(ep.clone()))
                .builder()
                .model_graph(g, Arc::default())
                .build()?;
            anyhow::ensure!(
                session.execution_provider_fallback_report().is_none(),
                "unexpected CPU fallback"
            );
            Ok(session)
        };
        // Non-contiguous state outputs share a producer with discarded scores.
        let mut b = GraphBuilder::new(Limits {
            max_nodes: 16,
            max_inline_bytes: 1024,
        });
        let x = b.input("x", DataType::Float32, static_shape([1, 4]))?;
        let first = b.ops().unary("Neg", &x)?;
        let scores = b.ops().unary("Exp", &first)?;
        let second = b.ops().unary("Abs", &first)?;
        b.output("first", &first)?;
        b.output("scores", &scores)?;
        b.output("second", &second)?;
        let (builder, source) = options
            .resources
            .clone()
            .with_providers(nxrt_session::ExecutionProviderOrder::new(ep.clone()))
            .builder()
            .model_graph(b.finish()?, Arc::default())
            .with_profile_source()?;
        let mut session = builder.build()?;
        let mut sampler = DeviceLogitsSampler::new(ep.clone());
        sampler.source = Some(source);
        let (priming, slots) = sampler
            .priming_profile(&session, |n| n != "scores")
            .context("expected a state-only plugin graph")?;
        assert_eq!(slots.as_slice(), &[0, 2]);
        for sign in [1., -1.] {
            let x = Tensor::from_f32(&[1, 4], &[sign, -sign, 0., 3.])?;
            let full = session.run(&[("x", &x)])?;
            let compact = priming.run(&[("x", &x)])?;
            assert_eq!(compact.len(), 2);
            for (actual, &i) in compact.iter().zip(slots.iter()) {
                assert_eq!(actual.to_vec_f32(), full[i].to_vec_f32());
            }
        }
        check(prepare)
    }
}
