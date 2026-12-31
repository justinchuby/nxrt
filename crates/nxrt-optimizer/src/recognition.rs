//! Shared structural rules for provider-owned rewrites.

use nxrt_ir::pattern::{
    BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern, PatternError,
    ValueCapture,
};
use nxrt_ir::{Graph, NodeId, ValueId};
use std::sync::LazyLock;

use crate::{OptimizerError, Result};

/// Both the native optimizer and strict ORT-boundary matchers compile
/// this expression with their own boundary policy.
pub const SWIGLU_EXPRESSION: &str = "(x, up) => {
        gate = Swish(x)
        out = Mul(gate, up) | Mul(up, gate)
        return out
    }";

/// General two-input gate. Unlike Swish the second operand may be a
/// different value, with independent broadcast and layout constraints.
pub static SIGMOID_MUL_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "Sigmoid product",
        "(a, b) => {
            sig = Sigmoid(a)
            out = Mul(sig, b) | Mul(b, sig)
            return out
        }",
        "out",
    )
    .expect("built-in SigmoidMul pattern must compile; fix its textual definition")
});

/// Exact shared-input SiLU decomposition, in either multiplication order.
pub static SILU_DECOMPOSITION: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "SiLU decomposition",
        "(x) => {
            sigmoid = Sigmoid(x)
            out = Mul(x, sigmoid) | Mul(sigmoid, x)
            return out
        }",
        "sigmoid",
    )
    .expect("built-in SiLU pattern must compile; fix its textual definition")
});

/// Quantized projection plus a separate bias; eligibility remains EP-owned.
static PRIVATE_NBITS_BIAS: LazyLock<RecognitionRule> =
    LazyLock::new(|| nbits_bias_rule(nxrt_ir::RUNTIME_DOMAIN));
static LEGACY_NBITS_BIAS: LazyLock<RecognitionRule> =
    LazyLock::new(|| nbits_bias_rule("com.microsoft"));
fn nbits_bias_rule(domain: &str) -> RecognitionRule {
    RecognitionRule::parse(
        "MatMulNBits bias",
        &"(args:slots[0:*], bias) => {
            projection = DOMAIN.MatMulNBits(...args)
            out = Add(projection, bias) | Add(bias, projection)
            return out
        }"
        .replace("DOMAIN", domain),
        "out",
    )
    .expect("built-in MatMulNBits bias pattern must compile; fix its textual definition")
}

/// Immutable admission facts for the proposed output-side Add.
pub struct ProjectionBias {
    /// Inspect the producer before moving its bias across a rounding boundary.
    pub projection: NodeId,
    pub group_index: Option<ValueId>,
    pub bias: ValueId,
    pub result: ValueId,
}

/// Fuse an output-side vector add without replacing its public result.
/// The provider decides whether its arithmetic and storage are supported.
/// Optional slots are retained, including asymmetric zero points.
pub fn rewrite_matmul_nbits_bias(
    domain: &str,
    target_domain: Option<&str>,
    graph: &mut Graph,
    admit: impl Fn(&Graph, ProjectionBias) -> bool,
    lower: impl Fn(&mut nxrt_ir::Node),
) -> Result<()> {
    use nxrt_ir::{DataType, Dim};
    let rule = match domain {
        nxrt_ir::RUNTIME_DOMAIN => &*PRIVATE_NBITS_BIAS,
        "com.microsoft" => &*LEGACY_NBITS_BIAS,
        _ => return Ok(()),
    };
    let target_domain = target_domain.unwrap_or(domain);
    crate::selection::rewrite_batch(graph, target_domain, 1, |g, batch| {
        let session = MatchSession::new(g)?;
        for (_, matched) in rule.candidates(&session)? {
            let m = &matched;
            let add = capture_node(m, "out")?;
            let projection = capture_node(m, "projection")?;
            let mid = capture_value(m, "projection")?;
            let bias = capture_value(m, "bias")?;
            let result = capture_value(m, "out")?;
            let a = g.node(add);
            let p = g.node(projection);
            if crate::selection::private_use(g, mid).map(|(id, _)| id) != Some(add)
                || !a.attributes.is_empty()
                || !a.overload.is_empty()
                || !p.overload.is_empty()
                || a.has_runtime_artifact()
                || p.has_runtime_artifact()
                || !matches!(g.effective_opset(a), Some(7..=29))
                || g.effective_opset(p) != Some(1)
                || !matches!(p.inputs(), [Some(_), Some(_), Some(_), ..])
                || p.inputs().len() > 6
                || p.inputs().get(5).is_some_and(Option::is_some)
                || p.outputs() != [Some(mid)]
                || a.outputs() != [Some(result)]
            {
                continue;
            }
            let ty = g.value(mid).dtype();
            let Some(n) = p
                .attr("N")
                .and_then(|a| a.as_int())
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if n == 0
                || !matches!(
                    ty,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                )
                || g.value(bias).dtype() != ty
                || g.value(result).dtype() != ty
                || g.value(bias).shape() != [Dim::Static(n)]
                || g.value(mid).shape().last() != Some(&Dim::Static(n))
                || g.value(result).shape() != g.value(mid).shape()
            {
                continue;
            }
            let proposal = ProjectionBias {
                projection,
                group_index: p.inputs().get(4).copied().flatten(),
                bias,
                result,
            };
            if !admit(g, proposal) {
                continue;
            }
            let mut fused = p.clone();
            fused.set_domain(target_domain);
            fused.resize_inputs(6, None);
            fused.set_input(5, Some(bias));
            fused.set_outputs(vec![Some(result)]);
            lower(&mut fused);
            batch.offer(vec![add, projection], fused)?;
        }
        Ok(())
    })?;
    Ok(())
}

/// Select the Attention anchor and its narrowing stores together. Loads
/// can be shared, so Region::apply only prunes them after their final use.
/// The recognizer proves shape-reader redirections. The provider decides
/// whether its physical cache extent permits those observers.
pub fn rewrite_storage_attention(
    graph: &mut Graph,
    precision: nxrt_ir::storage_attention::KvComputePrecision,
    admit: impl Fn(&Graph, &nxrt_ir::storage_attention::Region) -> bool,
) -> Result<()> {
    use crate::selection::{Candidate, Selection};
    use nxrt_ir::storage_attention::{Recognition, recognize};
    if graph
        .opset_import(nxrt_ir::RUNTIME_DOMAIN)
        .is_some_and(|v| v != 1)
    {
        return Ok(());
    }
    let regions = {
        let session = MatchSession::new(graph)?;
        let mut selection = None;
        let mut skipped = std::collections::HashSet::new();
        let mut accepted = Vec::new();
        for (id, node) in graph.nodes().iter() {
            if !node.is_default_domain() || node.op_type != "Attention" {
                continue;
            }
            let Recognition::Matched(region) = recognize(graph, &session, id, precision)? else {
                continue;
            };
            if !admit(graph, &region) {
                continue;
            }
            if selection.is_none() {
                let order = graph
                    .topological_order()
                    .map_err(|e| OptimizerError::from(vec![e]))?;
                selection = Some(Selection::new(graph, &order));
            }
            let replacement = region.replacement();
            let stores = replacement
                .output_values()
                .filter_map(|v| graph.value(v).producer())
                .filter(|&p| p != id);
            let candidate = Candidate::new(id, stores).publish(replacement.output_values());
            if selection.as_mut().expect("initialized above").commit(
                candidate,
                &mut skipped,
                || true,
            ) {
                accepted.push(region);
            }
        }
        accepted
    };
    for region in regions {
        region.apply(graph)?;
    }
    Ok(())
}

pub fn capture_value(
    matched: &Match<'_>,
    name: &str,
) -> std::result::Result<ValueId, PatternError> {
    matched.value(name)?.map(|value| value.id()).ok_or_else(|| {
        PatternError::predicate(format!(
            "required recognition capture {name:?} is absent; fix the rule's present-value contract"
        ))
    })
}

pub fn capture_node(matched: &Match<'_>, name: &str) -> std::result::Result<NodeId, PatternError> {
    let value = capture_value(matched, name)?;
    matched.graph().value(value).producer().ok_or_else(|| {
        PatternError::predicate(format!(
            "recognition capture {name:?} has no producer; select an operator output"
        ))
    })
}

/// A compile-once rule with an explicit traversal anchor.
///
/// The anchor need not be the pattern's last operator. This preserves a
/// provider's existing rewrite order while the IR engine recognizes the DAG.
/// Prefer readable text in a `LazyLock` for fixed built-ins; use
/// [`Self::from_pattern`] for generated/composed typed definitions.
#[derive(Clone, Debug)]
pub struct RecognitionRule {
    name: String,
    pattern: Pattern,
    anchor: ValueCapture,
}

impl RecognitionRule {
    /// Compile fixed declarative native text and resolve its traversal anchor.
    /// Cache built-ins once rather than parsing during graph traversal.
    pub fn parse(name: &str, text: &str, anchor: &str) -> Result<Self> {
        let pattern = Pattern::parse_native(text)?;
        Self::from_pattern(name, pattern, anchor)
    }

    /// Wrap an already compiled pattern, including a generated typed definition.
    pub fn from_pattern(name: &str, pattern: Pattern, anchor: &str) -> Result<Self> {
        let anchor = pattern.value_capture(anchor)?;
        Ok(Self {
            name: name.into(),
            pattern,
            anchor,
        })
    }

    pub fn is_anchor_candidate(&self, node: &nxrt_ir::Node) -> bool {
        self.anchor.is_producer_candidate(node)
    }

    /// Match a component structurally; the caller checks the assembled rewrite
    /// boundary once all components and retained outputs are known.
    pub(crate) fn match_component_at<'g>(
        &self,
        session: &MatchSession<'g>,
        root: NodeId,
    ) -> std::result::Result<Option<Match<'g>>, PatternError> {
        session.match_at(&self.pattern, root, MatchOptions::default())
    }

    /// Visit deterministic closed-region matches using a prepared graph index.
    /// Returned values may escape; intermediate values must remain internal,
    /// including uses through descendant lexical captures.
    pub fn candidates<'g>(&self, session: &MatchSession<'g>) -> Result<Vec<(NodeId, Match<'g>)>> {
        let mut candidates = Vec::new();
        for matched in session.find_matches(
            &self.pattern,
            MatchOptions {
                boundary: BoundaryPolicy::OrtBoundary,
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            let value = matched.captured(&self.anchor)?.ok_or_else(|| {
                OptimizerError::Fusion(format!(
                    "recognition rule {:?} has an absent traversal anchor; bind a present operator output",
                    self.name
                ))
            })?;
            let node = value.value().producer().ok_or_else(|| {
                OptimizerError::Fusion(format!(
                    "recognition rule {:?} anchors on a non-produced value; select an operator output",
                    self.name
                ))
            })?;
            candidates.push((node, matched));
        }
        candidates.sort_by_key(|(node, matched)| (*node, matched.selected_alternative()));
        Ok(candidates)
    }

    /// Recognize immutable graphs and apply provider-owned plans separately.
    ///
    /// Preparation and enumeration are reused until a rewrite is selected.
    /// After mutation, rebuild the session: captures/indexes never survive a
    /// graph revision. Continue above the previous anchor, like an ordered
    /// single-pass provider walk; eligibility predicates read the current graph.
    pub fn rewrite<P>(
        &self,
        graph: &mut Graph,
        mut prepare: impl FnMut(&Graph, &Match<'_>) -> Result<Option<P>>,
        mut apply: impl FnMut(&mut Graph, P),
    ) -> Result<bool> {
        let mut after = None;
        let mut changed = false;
        loop {
            let next = {
                let session = MatchSession::new(graph)?;
                let mut selected = None;
                for (anchor, matched) in self.candidates(&session)? {
                    if after.is_some_and(|previous| anchor <= previous) {
                        continue;
                    }
                    if let Some(plan) = prepare(graph, &matched)? {
                        selected = Some((anchor, plan));
                        break;
                    }
                }
                selected
            };
            let Some((anchor, plan)) = next else {
                return Ok(changed);
            };
            apply(graph, plan);
            after = Some(anchor);
            changed = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node};

    fn unary(graph: &mut Graph, op: &str, input: ValueId) -> (NodeId, ValueId) {
        let output = graph.create_value(DataType::Float32, vec![]);
        let node = graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
        (node, output)
    }

    #[test]
    fn production_recognition_scales_past_one_query_candidate_limit() {
        let rule = RecognitionRule::parse(
            "large graph identity",
            "(x)=>{out=Identity(x);return out}",
            "out",
        )
        .unwrap();
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let outputs = (0..10_001)
            .map(|_| unary(&mut graph, "Identity", x).1)
            .collect();
        graph.set_outputs(outputs);
        let session = MatchSession::new(&graph).unwrap();
        let candidates = rule.candidates(&session).expect(
            "independent roots must not exhaust one small query's aggregate candidate budget",
        );
        assert_eq!(candidates.len(), 10_001);
    }

    #[test]
    fn rewrite_reprepares_captures_after_upstream_rewiring() {
        let rule = RecognitionRule::parse(
            "bypass",
            "(x)=>{copy=Identity(x);out=Neg(copy);return out}",
            "copy",
        )
        .unwrap();
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let (_, first) = unary(&mut graph, "Identity", x);
        let (_, first_out) = unary(&mut graph, "Neg", first);
        let (_, second) = unary(&mut graph, "Identity", first_out);
        let (_, out) = unary(&mut graph, "Neg", second);
        graph.add_output(out);
        let mut inputs = Vec::new();
        rule.rewrite(
            &mut graph,
            |_, matched| {
                let input = capture_value(matched, "x")?;
                inputs.push(input);
                Ok(Some((
                    input,
                    capture_value(matched, "out")?,
                    matched.nodes().to_vec(),
                )))
            },
            |graph, (input, output, nodes)| {
                graph.replace_all_uses(output, input);
                graph.remove_nodes(&nodes);
            },
        )
        .unwrap();
        assert_eq!(inputs, [x, x]);
        assert_eq!(graph.outputs(), [x]);
        assert_eq!(graph.num_nodes(), 0);
        graph.validate().unwrap();
    }

    #[test]
    fn alternatives_are_prioritized_at_the_logical_anchor() {
        let rule = RecognitionRule::parse(
            "optional tail",
            "(x)=>{copy=Identity(x);out=Neg(copy)|copy;return out}",
            "copy",
        )
        .unwrap();
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let (copy, value) = unary(&mut graph, "Identity", x);
        let (_, out) = unary(&mut graph, "Neg", value);
        graph.add_output(out);
        let session = MatchSession::new(&graph).unwrap();
        let candidates = rule.candidates(&session).unwrap();
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].0, copy);
        assert_eq!(capture_value(&candidates[0].1, "out").unwrap(), out);
    }
}
