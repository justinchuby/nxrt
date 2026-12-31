//! Plan disjoint AMD replacements on the immutable provider graph. The
//! Device adapter independently validates the actual partition boundary.
use nxrt_ir::{
    Graph, Node,
    graph_rewrite::{ClosedReplacement, Result},
    pattern::{BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};
use nxrt_optimizer::selection::{Candidate, Selection};
use std::collections::HashSet;

pub(crate) const DOMAIN: &str = "pkg.nxrt._private.amdgpu";

pub(crate) fn select(
    graph: &Graph,
    pattern: &Pattern,
    prepare: impl Fn(&Match<'_>) -> Result<Option<Node>>,
) -> Result<Vec<ClosedReplacement>> {
    if graph.opset_import("") != Some(crate::ONNX_OPSET)
        || graph.opset_import(DOMAIN).is_some_and(|v| v != 1)
    {
        return Ok(Vec::new());
    }
    let matches = MatchSession::new(graph)?.find_matches(
        pattern,
        MatchOptions {
            boundary: BoundaryPolicy::OrtBoundary,
            budget_scope: MatchBudgetScope::Root,
            ..Default::default()
        },
    )?;
    if matches.is_empty() {
        return Ok(Vec::new());
    }
    let order = graph.topological_order().map_err(|e| vec![e])?;
    let mut selection = Selection::new(graph, &order);
    let mut skipped = HashSet::new();
    let mut replacements = Vec::new();
    for matched in matches {
        let members = matched.nodes();
        if members.len() < 2
            || members
                .iter()
                .any(|id| graph.node(*id).has_runtime_artifact())
        {
            continue;
        }
        let Some(replacement) = prepare(&matched)? else {
            continue;
        };
        let candidate = Candidate::new(replacement.id(), members.iter().copied())
            .publish(replacement.output_values());
        if selection.commit(candidate, &mut skipped, || true) {
            replacements.push(ClosedReplacement {
                source_nodes: members.to_vec(),
                replacement,
            });
        }
    }
    Ok(replacements)
}

#[cfg(all(test, feature = "fusion-ablation"))]
pub(crate) fn check_ablation(
    graph: &Graph,
    rule: nxrt_optimizer::ablation::Fusion,
    make: impl Fn() -> Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>,
) {
    use nxrt_optimizer::ablation::Ablation;
    for enabled in [true, false] {
        let mut policy = Ablation::default()
            .observed()
            .with_registry(crate::fusion::Rules::RULES);
        if !enabled {
            policy = policy.without_exact([rule.clone()]);
        }
        let mut passes = vec![make()];
        policy.register(&mut passes);
        for pass in passes {
            pass.closed_device_replacements(graph).unwrap();
        }
        let counts = &policy.snapshot()[&rule];
        assert_eq!(
            (counts.proposals, counts.changed, counts.skipped),
            (usize::from(enabled), 0, usize::from(!enabled))
        );
    }
}
