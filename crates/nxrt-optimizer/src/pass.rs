//! Pass infrastructure: the [`OptimizationPass`] trait, a minimal
//! [`PassContext`], and the [`run_passes`] pipeline runner (see
//! `docs/architecture/ORT2.md` §18.1).

use nxrt_ir::Graph;
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext, Result};
use nxrt_tracer::{Args, SpanGuard};

fn optimizer_span(pass_name: &str) -> Option<SpanGuard> {
    nxrt_tracer::global_context()
        .filter(|trace| trace.is_enabled())
        .map(|trace| trace.span(format!("optimize.{pass_name}"), "optimize"))
}

/// Run `passes` over `graph` in order.
///
/// Each pass runs to completion, then — in debug builds only — its
/// [`postconditions`](OptimizationPass::postconditions) are checked. In release
/// builds the postcondition check is compiled out for speed, matching the
/// "checked in debug builds" contract of `docs/architecture/ORT2.md` §18.1.
pub fn run_passes(
    graph: &mut Graph,
    passes: &[Box<dyn OptimizationPass>],
    ctx: &PassContext,
) -> Result<()> {
    for pass in passes {
        let nodes_before = graph.num_nodes();
        let values_before = graph.values().len();
        let mut span = optimizer_span(pass.name());
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("nodes_before", nodes_before as u64)
                    .with("values_before", values_before as u64),
            );
        }
        pass.run(graph, ctx)?;
        #[cfg(debug_assertions)]
        pass.postconditions(graph)?;
        if let Some(span) = span.as_mut() {
            span.merge_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("nodes_before", nodes_before as u64)
                    .with("nodes_after", graph.num_nodes() as u64)
                    .with(
                        "nodes_delta",
                        graph.num_nodes() as i64 - nodes_before as i64,
                    )
                    .with("values_before", values_before as u64)
                    .with("values_after", graph.values().len() as u64),
            );
        }
    }
    Ok(())
}

/// Run a caller-selected folding pipeline and refresh shape facts between
/// rounds. Require a shrinking graph before revisiting any Shape consumers.
/// Keep every intermediate result exportable when the caller pins imports.
pub fn run_folding_passes(
    graph: &mut Graph,
    passes: &[Box<dyn OptimizationPass>],
    ctx: &PassContext,
    refresh: impl Fn(&mut Graph, usize) -> bool,
) -> Result<()> {
    let preserve = ctx.preserves_opsets() && graph.conflicting_opset().is_none();
    let trace = nxrt_tracer::global_context().filter(|trace| trace.is_enabled());
    loop {
        let before = graph.num_nodes();
        {
            let mut span = trace
                .as_ref()
                .map(|t| t.span("session.optimize_graph", "session"));
            if preserve {
                for pass in passes {
                    let snapshot = graph.clone();
                    run_passes(graph, std::slice::from_ref(pass), ctx)?;
                    if graph.conflicting_opset().is_some() {
                        *graph = snapshot;
                    }
                }
            } else {
                run_passes(graph, passes, ctx)?;
            }
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("passes", passes.len() as u64)
                        .with("nodes_before", before as u64)
                        .with("nodes_after_passes", graph.num_nodes() as u64),
                );
            }
        }
        let mut span = trace
            .as_ref()
            .map(|t| t.span("session.optimize_shape_inference", "session"));
        let revisit = refresh(graph, before);
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("nodes", graph.num_nodes() as u64)
                    .with("opset_domains", graph.opset_imports().len() as u64),
            );
        }
        if !revisit || graph.num_nodes() >= before {
            return Ok(());
        }
    }
}
