//! Qualify the serialized graph separately from the source and timed arms.
use super::*;
use nxrt_ir::Graph;
use nxrt_loader::{Model, encode_model, load_model_bytes_with_weights};

fn boundary(graph: &Graph) -> Result<Vec<(bool, String)>> {
    graph
        .inputs()
        .iter()
        .map(|id| (true, id))
        .chain(graph.outputs().iter().map(|id| (false, id)))
        .map(|(input, &id)| {
            graph
                .value(id)
                .name
                .clone()
                .map(|name| (input, name))
                .context("unnamed model boundary prevents replay")
        })
        .collect()
}

fn calls(graph: &Graph) -> Result<Vec<(String, String, String, u64)>> {
    graph
        .topological_order()
        .map_err(|e| anyhow::anyhow!("invalid reload plan {e:?}"))?
        .into_iter()
        .map(|id| {
            let node = graph.node(id);
            let revision = graph.effective_opset(node).with_context(|| {
                format!(
                    "missing effective opset for {}::{} at {id:?}",
                    node.domain(),
                    node.op_type
                )
            })?;
            Ok((
                node.domain().to_owned(),
                node.op_type.clone(),
                node.overload.clone(),
                revision,
            ))
        })
        .collect()
}

impl Args {
    pub(super) fn verify_reload(
        &self,
        catalog: &Catalog,
        source: InferenceSession,
        inputs: &[(&str, &Tensor)],
        expected: Vec<Tensor>,
        original: &[String],
    ) -> Result<()> {
        let signature = calls(source.graph())?;
        let ports = boundary(source.graph())?;
        let bytes =
            encode_model(&Model::new(source.graph()).with_weights(source.initializer_store()))
                .context("cannot serialize the final graph for --verify-reload")?;
        // Retain only plain host values across destruction of the original provider.
        let baseline = expected
            .iter()
            .map(|t| Ok((t.dtype, t.shape.clone(), t.try_as_host_bytes()?.to_vec())))
            .collect::<Result<Vec<_>>>()?;
        drop(expected);
        drop(source);

        let dir = std::path::Path::new(".");
        let (graph, weights) = load_model_bytes_with_weights(&bytes, dir, &Default::default())
            .context("reloading serialized ONNX from --verify-reload")?;
        let size = bytes.len();
        drop(bytes);
        ensure!(
            calls(&graph)? == signature && boundary(&graph)? == ports,
            "serialized ONNX changed call order, identity, effective opset or model ports"
        );
        let off = Ablation::default()
            .without_exact(
                catalog
                    .rules
                    .iter()
                    .filter(|r| r.optional() && r.descriptor().2 != "compiler")
                    .cloned(),
            )
            .observed();
        let id = discovery::instance_id();
        let provider = self.provider(off.clone(), catalog, id)?;
        let mut replay =
            InferenceSession::from_graph_with_provider(graph, weights, dir, provider, None)
                .context(
                    "building a fresh session with optional rewrites disabled for --verify-reload",
                )?;
        ensure!(
            replay.execution_provider_fallback_report().is_none(),
            "reload used a fallback provider"
        );
        let actual = replay.run(inputs)?;
        catalog.import(&off, id)?;
        ensure!(
            calls(replay.graph())? == signature && boundary(replay.graph())? == ports,
            "fresh session changed the reloaded calls or model ports"
        );
        let reloaded = plan(&replay, &off)?;
        ensure!(
            reloaded == original,
            "reloaded execution plan differs from the qualified plan: {reloaded:?} versus {original:?}"
        );
        for (rule, counts) in off.snapshot() {
            ensure!(
                !rule.optional() || rule.descriptor().2 == "compiler" || counts.changed == 0,
                "optional rule {:?} committed during reload",
                rule.key()
            );
        }
        ensure!(
            !baseline.is_empty() && baseline.len() == actual.len(),
            "reload changed output count or returned no outputs"
        );
        for (i, ((dtype, shape, data), tensor)) in baseline.iter().zip(&actual).enumerate() {
            ensure!(
                *dtype == tensor.dtype
                    && *shape == tensor.shape
                    && data == tensor.try_as_host_bytes()?,
                "reload output {i} differs in dtype, shape or bytes from the original execution"
            );
        }
        println!(
            "{}",
            json!({"status":"reloaded", "bytes":size, "outputs":actual.len(),
            "plan":reloaded, "stats":report(&off)})
        );
        Ok(())
    }
}
