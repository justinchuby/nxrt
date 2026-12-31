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

/// Keep registration order and mode precedence identical in the Linux
/// provider and the host-only proposal / wire tests.
#[cfg(any(target_os = "linux", feature = "fusion-ablation"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Disabled,
    HipRtc,
    Masked,
    Aggregate,
}

#[cfg(any(target_os = "linux", feature = "fusion-ablation"))]
impl Profile {
    pub(crate) fn select(governed: bool, aggregate: bool, masked: bool, hiprtc: bool) -> Self {
        if governed {
            Self::Disabled
        } else if aggregate {
            Self::Aggregate
        } else if masked {
            Self::Masked
        } else if hiprtc {
            Self::HipRtc
        } else {
            Self::Disabled
        }
    }

    #[cfg(feature = "fusion-ablation")]
    pub(crate) fn controlled(
        self,
        policy: &nxrt_optimizer::ablation::Ablation,
    ) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let mut passes = self.passes();
        policy.register(&mut passes);
        passes
    }

    pub(crate) fn passes(self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        use crate::{cache_attention, recurrent_region, residual_rms, rotary_phase, swiglu};
        match self {
            Self::Disabled => vec![],
            Self::HipRtc => vec![
                Box::new(rotary_phase::Fuse),
                Box::new(swiglu::Fuse),
                Box::new(residual_rms::Fuse),
                Box::new(cache_attention::Fuse),
            ],
            Self::Masked => vec![Box::new(cache_attention::MaskedFuse)],
            Self::Aggregate => vec![
                Box::new(rotary_phase::Fuse),
                Box::new(cache_attention::MaskedFuse),
                Box::new(residual_rms::Fuse),
                Box::new(swiglu::Fuse),
                Box::new(recurrent_region::paired_q8::Fuse),
                Box::new(recurrent_region::Fuse),
            ],
        }
    }
}

#[cfg(all(test, feature = "fusion-ablation"))]
mod controls;
#[cfg(all(test, feature = "fusion-ablation"))]
pub(crate) use controls::check_ablation;
