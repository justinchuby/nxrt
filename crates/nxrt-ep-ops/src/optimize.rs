//! Optional ONNX passes invoked by native providers on a private candidate.
use nxrt_ep_api::{ExecutionProvider, capability};
use nxrt_ir::{
    Graph,
    graph_rewrite::{OptimizerError, PassContext, Result},
};
use onnx_std::{OpsetDomain, VersionConverter, pipeline::has_opset_domain_nodes};

/// Convert a provider's private candidate to the standard ONNX version it
/// implements, including control-flow bodies, local overrides and the
/// functions its nodes call. A provider calls this from `optimize_graph` when
/// it implements only the current revision. It ignores the caller's limits on
/// optional rewrites and never leaves a partially converted candidate. A
/// structurally invalid graph stays untouched so the host reports its original
/// diagnostic.
pub fn require_current_opset(graph: &mut Graph, provider: &str) -> Result<()> {
    if graph.validate().is_err() {
        return Ok(());
    }
    onnx_std::pipeline::require_current_opset(graph).map_err(|source| {
        OptimizerError::RequiredRewrite {
            provider: provider.to_owned(),
            requirement: format!(
                "the standard ONNX domain at opset {}",
                OpsetDomain::Standard.latest()
            ),
            source: Box::new(source),
        }
    })
}

/// Run the shared native pipeline. Providers with different matching needs
/// can call `upgrade` alone or work directly on the original graph.
pub fn standard(graph: &mut Graph, ctx: &PassContext, ep: &dyn ExecutionProvider) -> Result<()> {
    if ctx.required_only() || graph.validate().is_err() {
        return Ok(());
    }
    upgrade(graph, ctx, ep);
    // Leave invalid candidates intact so the host can report the original
    // typed error or try another provider before folding hides a bad operand.
    if nxrt_loader::validate_native_operators(graph).is_err() {
        return Ok(());
    }
    fold_and_fuse(graph, ctx)
}

/// Fold and fuse a partition whose standard-domain nodes already execute at
/// the provider's version. The plugin must admit the complete
/// final plan, including its boundary. A decline discards every rewrite.
pub fn standard_for_partition<T>(
    mut graph: Graph,
    ctx: &PassContext,
    lower: impl FnOnce(&Graph) -> Option<T>,
) -> Result<Option<T>> {
    if graph.validate().is_err() {
        return Ok(None);
    }
    if nxrt_loader::validate_native_operators(&graph).is_err() {
        return Ok(None);
    }
    fold_and_fuse(&mut graph, ctx)?;
    Ok(lower(&graph))
}

fn fold_and_fuse(graph: &mut Graph, ctx: &PassContext) -> Result<()> {
    let passes = if ctx.folding_only() {
        nxrt_optimizer::default_passes()
    } else {
        nxrt_optimizer::standard_fusion_passes_with_config(nxrt_optimizer::StandardOpFusionConfig {
            allow_opset_bump: !ctx.preserves_opsets(),
            ..Default::default()
        })
    };
    nxrt_optimizer::run_folding_passes(
        graph,
        &passes,
        ctx,
        onnx_std::pipeline::refresh_after_folding,
    )
}

/// Try each domain transactionally. A rejected candidate never changes the
/// source, and another provider's coverage cannot justify the upgrade.
pub fn upgrade(graph: &mut Graph, ctx: &PassContext, ep: &dyn ExecutionProvider) {
    if ctx.preserves_opsets() {
        return;
    }
    upgrade_with(graph, ep.name(), |_, candidate, report| {
        let mut claims = std::collections::HashMap::new();
        report.changed_nodes.iter().all(|change| {
            let Some(scope) = change.resolve_scope(candidate) else {
                return false;
            };
            let Some(node) = scope.try_node(change.node_id) else {
                return false;
            };
            let op = &node.op_type;
            if !(node.is_default_domain() || OpsetDomain::Ml.matches(node.domain()))
                || capability::is_control_flow_op(op, node.domain())
                || capability::is_container_op(op, node.domain())
            {
                return true;
            }
            let version = scope
                .effective_opset(node)
                .unwrap_or(u64::from(report.target_opset));
            if capability::node_capability_at_opset(scope, node, version, ep).is_supported() {
                return true;
            }
            let Some(initializers) = ctx.initializer_resolver() else {
                return false;
            };
            claims
                .entry(std::ptr::from_ref(scope))
                .or_insert_with(|| {
                    ep.claim_source_graph(scope, initializers)
                        .map(|ids| ids.into_iter().collect::<std::collections::HashSet<_>>())
                })
                .as_ref()
                .is_ok_and(|ids| ids.contains(&node.id()))
        })
    });
}

/// Adopt the current version only when it lets `ep` claim more of the source
/// graph. A plugin that reads every version keeps its claims and the source
/// form, while one that implements only the current revision gains the nodes it
/// could not read before. Fallback support never justifies a conversion, and a
/// conversion that loses a claim is rejected. The probe is the provider's own
/// requirement, so it ignores the caller's limits on optional rewrites.
pub fn upgrade_when_claims_grow(graph: &mut Graph, ctx: &PassContext, ep: &dyn ExecutionProvider) {
    let Some(initializers) = ctx.initializer_resolver() else {
        return;
    };
    upgrade_with(graph, ep.name(), |source, candidate, _| {
        // Conversion adds helper values without facts, so a rank-sensitive
        // plugin would decline them; refresh before asking it to claim.
        onnx_std::pipeline::refresh_shapes(candidate);
        let claim = |scope: &Graph| {
            ep.claim_source_graph(scope, initializers)
                .map(|ids| ids.into_iter().collect::<std::collections::HashSet<_>>())
        };
        let (Ok(before), Ok(after)) = (claim(source), claim(candidate)) else {
            return false;
        };
        // Conversion keeps the identity of each source node and may add helpers.
        before.is_subset(&after)
            && after
                .iter()
                .any(|id| source.try_node(*id).is_some() && !before.contains(id))
    });
}

fn upgrade_with(
    graph: &mut Graph,
    provider: &str,
    accepts: impl Fn(&Graph, &mut Graph, &onnx_std::ConvertReport) -> bool,
) {
    let mut converter = None;
    for domain in [OpsetDomain::Standard, OpsetDomain::Ml] {
        if !has_opset_domain_nodes(graph, domain) {
            continue;
        }
        let (candidate, report) = match converter
            .get_or_insert_with(VersionConverter::for_runtime)
            .convert_domain_graph_candidate(graph, domain, domain.latest())
        {
            Ok(pair) => pair,
            Err(error) => {
                tracing::warn!(%error, "retaining source ONNX opset");
                continue;
            }
        };
        if !report.is_success() {
            tracing::warn!(diagnostics = %report.diagnostics(), "retaining source ONNX opset");
            continue;
        }
        let Some(mut candidate) = candidate else {
            continue;
        };
        if accepts(graph, &mut candidate, &report) {
            if !report.messages.is_empty() {
                tracing::warn!(domain = domain.name(), diagnostics = %report.diagnostics(), "ONNX opset conversion succeeded with diagnostics");
            }
            *graph = candidate;
        } else {
            tracing::warn!(
                provider,
                domain = domain.name(),
                "provider declined converted ONNX graph, keeping source opset"
            );
        }
    }
}
