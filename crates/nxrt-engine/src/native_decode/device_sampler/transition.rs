//! Bind one-row selection directly to the forward's terminal score edge.
use super::super::cpu::NativeCpuSelection;
use super::*;
use nxrt_ir::{Attribute, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Input, Limits},
    nn::sampling::{self, Categorical},
};

const DRAW: &str = "__nxrt_selection_draw";
const TOKEN: &str = "__nxrt_selection_id";

#[derive(Default)]
pub(super) struct Cache {
    last: Option<(Option<Categorical>, Option<InferenceSession>)>,
}

fn selector(vocab: usize, policy: Option<Categorical>) -> anyhow::Result<Graph> {
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 96,
        max_inline_bytes: 4096,
    });
    let x = b.input("scores", DataType::Float32, static_shape([1, 1, vocab]))?;
    let id = if let Some(policy) = policy {
        let draw = b.input(DRAW, DataType::Float32, static_shape([1, 1, 1]))?;
        policy.add_to(&mut b.ops(), &x, &draw)?
    } else {
        sampling::greedy(&mut b.ops(), &x)?
    };
    let mut op = b.ops();
    let mag = op.unary("Abs", &x)?;
    let finite = op.onnx("LessOrEqual", &[(&mag).into(), Input::F32(f32::MAX)], &[])?;
    let invalid = op.unary("Not", &finite)?;
    let invalid = op.cast(&invalid, DataType::Float32)?;
    let any = op.onnx(
        "ReduceMax",
        &[(&invalid).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let valid = op.onnx("Equal", &[(&any).into(), Input::F32(0.)], &[])?;
    let checked = op.onnx(
        "Where",
        &[(&valid).into(), (&id).into(), Input::I64(-1)],
        &[],
    )?;
    b.output(TOKEN, &checked)?;
    Ok(b.finish()?)
}

fn append(g: &mut Graph, port: &str, tail: &Graph) -> anyhow::Result<()> {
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
            DRAW.to_string()
        } else if tail.outputs().contains(&id) {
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
    g.set_outputs(outputs);
    Ok(())
}

fn compile(
    source: &nxrt_session::ProfileSource,
    session: &InferenceSession,
    port: &str,
    vocab: usize,
    policy: Option<Categorical>,
) -> anyhow::Result<InferenceSession> {
    let mut graph = source.graph().clone();
    append(&mut graph, port, &selector(vocab, policy)?)?;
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

type BoundSelection<'a> = (
    &'a mut InferenceSession,
    usize,
    Option<(&'static str, Tensor)>,
);

impl DeviceLogitsSampler {
    pub(in super::super) fn transition<'a>(
        &'a mut self,
        session: &InferenceSession,
        port: &str,
        selection: NativeCpuSelection<'_>,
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
            NativeCpuSelection::Greedy => (None, None),
            NativeCpuSelection::Sampled(p) => (
                Some(Categorical {
                    temperature: p.temperature,
                    temperature_last: p.temperature_last,
                    top_k: p.top_k,
                    top_p: p.top_p,
                    min_p: p.min_p,
                }),
                Some(p.rng_value),
            ),
            _ => return Ok(None),
        };
        let cache = self
            .transition
            .get_mut()
            .map_err(|_| anyhow::anyhow!("transition lock poisoned"))?;
        if cache.last.as_ref().is_none_or(|(p, _)| *p != policy) {
            let compiled = compile(source, session, port, *vocab, policy)
                .and_then(|s| {
                    anyhow::ensure!(
                        admits(&s),
                        "provider did not reauthorize state aliases on the selection profile"
                    );
                    Ok(s)
                })
                .map_err(|err| tracing::debug!(%err,"provider did not admit joined selection"))
                .ok();
            cache.last = Some((policy, compiled));
        }
        let Some((_, Some(s))) = cache.last.as_mut() else {
            return Ok(None);
        };
        let arg = draw
            .map(|x| Tensor::from_f32(&[1, 1, 1], &[x]))
            .transpose()?
            .map(|t| (DRAW, t));
        Ok(Some((s, *vocab, arg)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(prepare: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
        let policy = Categorical {
            temperature: 0.75,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            temperature_last: true,
        };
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
        check(prepare)
    }
}
