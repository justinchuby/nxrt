//! Inspect authored Mobius graphs before provider rewriting can hide regressions.
//! This is a test assertion, never a runtime transformation.
use nxrt_ir::{Graph, Node, ValueId};
use std::collections::{HashMap, HashSet};

#[track_caller]
pub fn checked(graph: Graph) -> Graph {
    assert_clean(&graph);
    graph
}

/// Inspect an imported model in place before the runtime rewrites its graph.
#[track_caller]
pub fn assert_clean(graph: &Graph) {
    check(graph, false)
}

/// Some fixtures deliberately compare independent implementations or repeat a
/// module with the same operands. Check sharing within each output in those tests.
#[track_caller]
pub fn comparison(graph: Graph) -> Graph {
    check(&graph, true);
    graph
}

#[track_caller]
fn check(graph: &Graph, comparison: bool) {
    let mut issues = Vec::new();
    inspect(graph, &mut issues, comparison);
    assert!(
        issues.is_empty(),
        "Mobius graph quality violations:\n{}",
        issues.join("\n")
    );
}

use nxrt_optimizer::expression::{self, Activation, plain, span};

// Match source parameters, not arbitrary broadcast operands. Follow a
// single parameter read, never a scaled projection or a residual branch.
fn linear_parameter(g: &Graph, mut id: ValueId) -> Option<&str> {
    if let Some(producer) = g.value(id).producer() {
        let read = g.node(producer);
        if !plain(read) || !matches!(read.op_type.as_str(), "Cast" | "DequantizePacked") {
            return None;
        }
        id = (*read.inputs().first()?)?;
    }
    g.is_constant_initializer(id).then_some(())?;
    g.value(id).name.as_deref()
}

fn redundant(g: &Graph, n: &Node, exposed: &HashSet<ValueId>) -> Option<&'static str> {
    let x = (*n.inputs().first()?)?;
    let input = g.value(x);
    let private = |v| g.num_uses(v) == 1 && !exposed.contains(&v);
    match n.op_type.as_str() {
        "Add" => {
            let y = (*n.inputs().get(1)?)?;
            [(x, y), (y, x)].into_iter().find_map(|(product, bias)| {
                if !private(product) || g.value(bias).rank()? != 1 {
                    return None;
                }
                let gemm = g.node(g.value(product).producer()?);
                nxrt_ir::gemm::projection_trans_b(g, gemm)?;
                let layer = linear_parameter(g, gemm.inputs()[1]?)?.strip_suffix(".weight")?;
                (linear_parameter(g, bias)?.strip_suffix(".bias")? == layer)
                    .then_some("pass the Linear bias as Gemm input C")
            })
        }
        "Cast" | "CastLike" | "Transpose" | "Expand" | "Reshape" => {
            if n.op_type == "Expand"
                && private((*n.outputs().first()?)?)
                && expression::implicit_broadcast(g, n).is_some()
            {
                return Some("let the consumer broadcast against its existing operand");
            }
            let source = expression::identity(g, n, exposed)?;
            Some(match n.op_type.as_str() {
                "Cast" => "reuse the same dtype instead of Cast",
                "CastLike" => "reuse the same dtype instead of CastLike",
                "Reshape" if source != x => "remove inverse Reshape pair",
                "Transpose" if source == x => "remove identity Transpose",
                "Transpose" => "remove inverse Transpose pair",
                _ => "reuse input instead of a no-op view",
            })
        }
        "Gather" => {
            expression::selected_dimensions(g, n)?;
            span(g, g.node(input.producer()?))?
                .iter()
                .any(|d| !d.is_static())
                .then_some("use a literal for static dimensions selected from Shape")
        }
        "Shape" => span(g, n)?
            .iter()
            .all(|d| d.is_static())
            .then_some("use a literal for the static Shape span"),
        "Size" if input.tensor_shape()?.iter().all(|d| d.is_static()) => {
            Some("use a literal for the static Size")
        }
        "Mul" => {
            let kind = expression::activation(g, n, exposed)?.kind;
            (g.effective_opset(n)? >= kind.schema().1).then_some(match kind {
                Activation::HardSwish => "express x * HardSigmoid(x, 1/6, 1/2) with HardSwish",
                Activation::Swish => "express x * Sigmoid(x) with Swish",
                Activation::Mish => "express x * Tanh(Softplus(x)) with Mish",
            })
        }
        _ => None,
    }
}

pub fn inspect(g: &Graph, issues: &mut Vec<String>, comparison: bool) {
    // A lexical capture is a use even without an ordinary input edge.
    let captures = g.captured_inputs_by_node();
    let mut live = HashMap::<_, HashSet<usize>>::new();
    let width = if comparison {
        1
    } else {
        g.outputs().len().max(1)
    };
    for (scope, roots) in g.outputs().chunks(width).enumerate() {
        for id in nxrt_optimizer::DeadNodeElimination::reachable(g, roots, &captures) {
            live.entry(id).or_default().insert(scope);
        }
    }
    // Consumer counts include input slots only. A captured intermediate
    // cannot be removed even when it has just one ordinary consumer.
    let exposed = g
        .outputs()
        .iter()
        .chain(captures.values().flatten())
        .copied()
        .collect();
    let mut seen = HashMap::new();
    // Value numbering finds duplicate chains even if their inner nodes
    // have different names. Do not canonicalize across comparison arms.
    let mut canonical = HashMap::new();
    let order = match g.topological_order_with_captured_inputs(&captures) {
        Ok(order) => order,
        Err(error) => {
            issues.push(format!(
                "{}: cannot audit invalid graph order: {error}",
                g.name
            ));
            return;
        }
    };
    for id in order {
        let n = g.node(id);
        if !plain(n) {
            continue;
        }
        let mut report = |reason: &str| {
            issues.push(format!(
                "{} {id:?} {} {}: {reason}",
                g.name, n.name, n.op_type
            ))
        };
        if !live.contains_key(&id) {
            report("no path to an output");
            continue;
        }
        if let Some(reason) = redundant(g, n, &exposed) {
            report(reason);
        }
        if let Some(key) = expression::key(g, n, |v| *canonical.get(&v).unwrap_or(&v)) {
            let earlier = seen.entry(key).or_insert_with(Vec::new);
            if let Some(prev) = earlier
                .iter()
                .find(|prev| !live[prev].is_disjoint(&live[&id]))
            {
                report(&format!("share common expression with {prev:?}"));
                if !comparison
                    && let (Some(output), Some(first)) =
                        (n.outputs()[0], g.node(*prev).outputs()[0])
                {
                    canonical.insert(output, first);
                }
            }
            earlier.push(id);
        }
    }
    // Branches often reuse node names and local IDs. Include the owner
    // and attribute so a failure can be located even in an unnamed body.
    for ((owner, attr), body) in g.subgraphs() {
        let start = issues.len();
        inspect(body, issues, false);
        for issue in &mut issues[start..] {
            *issue = format!("{} {owner:?} {attr:?} -> {issue}", g.name);
        }
    }
}
