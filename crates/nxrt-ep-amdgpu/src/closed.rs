//! Plan disjoint AMD replacements on the immutable provider graph. The
//! Device adapter independently validates the actual partition boundary.
use nxrt_ir::{
    Graph, Node, NodeId,
    graph_rewrite::{ClosedReplacement, Result},
    pattern::{BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};
use nxrt_optimizer::selection::{Candidate, Selection};
use std::collections::HashSet;

pub(crate) const DOMAIN: &str = "pkg.nxrt._private.amdgpu";

/// The pointwise implementation and cache elimination must accept the
/// same Cast schema, including the absence of rounding options.
pub(crate) fn cast_target(node: &Node, opset: u64) -> Option<nxrt_ir::DataType> {
    use nxrt_ir::DataType;
    if !node.is_default_domain()
        || node.op_type != "Cast"
        || opset != crate::ONNX_OPSET
        || !node.overload.is_empty()
        || node.attributes.len() != 1
        || !matches!(node.inputs(), [Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    DataType::from_onnx(i32::try_from(node.attr("to")?.as_int()?).ok()?)
        .filter(|ty| matches!(ty, DataType::Float16 | DataType::Float32))
}

/// Each pass owns one schedule for its immutable input. Build it only
/// when a matcher actually proposes a replacement.
pub(crate) struct Planner<'g> {
    graph: &'g Graph,
    selection: Option<Selection<'g>>,
    skipped: HashSet<NodeId>,
}

impl<'g> Planner<'g> {
    pub(crate) fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            selection: None,
            skipped: HashSet::new(),
        }
    }

    pub(crate) fn reserve<'a>(
        &mut self,
        regions: impl IntoIterator<Item = &'a ClosedReplacement>,
    ) -> Result<bool> {
        if self.graph.opset_import(DOMAIN).is_some_and(|v| v != 1) {
            return Ok(false);
        }
        if self.selection.is_none() {
            let order = self.graph.topological_order().map_err(|e| vec![e])?;
            self.selection = Some(Selection::new(self.graph, &order));
        }
        let plan = self.selection.as_mut().expect("initialized above");
        let candidates = regions.into_iter().map(|region| {
            Candidate::new(region.replacement.id(), region.source_nodes.iter().copied())
                .publish(region.replacement.output_values())
        });
        Ok(plan.commit_group(candidates, &mut self.skipped))
    }
}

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
    let mut planner = Planner::new(graph);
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
        let region = ClosedReplacement {
            source_nodes: members.to_vec(),
            replacement,
        };
        if planner.reserve([&region])? {
            replacements.push(region);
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
    let expected = make().closed_device_replacements(graph).unwrap().len();
    assert!(expected > 0);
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
            assert_eq!(
                pass.closed_device_replacements(graph).unwrap().len(),
                expected
            );
        }
        let counts = &policy.snapshot()[&rule];
        assert_eq!(
            (counts.proposals, counts.changed, counts.skipped),
            (expected * usize::from(enabled), 0, usize::from(!enabled))
        );
    }
}
