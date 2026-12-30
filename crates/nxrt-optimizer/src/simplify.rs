//! Portable simplifications for unplaced graphs. Keep value numbering separate
//! from view elimination so providers can defer sharing until after matching
//! single-consumer regions.
use crate::expression;
use crate::{OptimizationPass, OptimizerError, PassContext, Result};
use nxrt_ir::{Attribute, Graph, ValueId, WeightRef};
use std::collections::{HashMap, HashSet};

pub(crate) fn boundary(g: &Graph) -> HashSet<ValueId> {
    g.outputs()
        .iter()
        .copied()
        .chain(g.captured_inputs_by_node().into_values().flatten())
        .collect()
}

fn compatible(g: &Graph, a: ValueId, b: ValueId) -> bool {
    let a = g.value(a);
    let b = g.value(b);
    a.device.is_none()
        && b.device.is_none()
        && a.layout == b.layout
        && a.metadata_props.is_empty()
        && b.metadata_props.is_empty()
        && a.initializer_metadata_props.is_empty()
        && b.initializer_metadata_props.is_empty()
        && a.tensor_dtype().is_some()
        && a.tensor_dtype() == b.tensor_dtype()
        && a.tensor_shape().is_some()
        && a.tensor_shape() == b.tensor_shape()
}

/// Eliminate private identities and compose adjacent permutations.
pub struct SimplifyViews;
impl OptimizationPass for SimplifyViews {
    fn name(&self) -> &str {
        "SimplifyViews"
    }
    fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
        if !g.nodes().values().any(|n| {
            matches!(
                n.op_type.as_str(),
                "Cast" | "CastLike" | "Transpose" | "Reshape" | "Expand"
            )
        }) {
            return Ok(());
        }
        let exposed = boundary(g);
        let mut changed = false;
        for id in g
            .topological_order()
            .map_err(|e| OptimizerError::from(vec![e]))?
        {
            let node = g.node(id);
            let [Some(out)] = node.outputs() else {
                continue;
            };
            let out = *out;
            if exposed.contains(&out) || !expression::plain(node) {
                continue;
            }
            if let Some(source) = expression::identity(g, node, &exposed) {
                // The grouped projection matcher uses the explicit flatten /
                // restore views to prove route geometry. For a single selected
                // expert or a unit batch these can be identity reshapes.
                if node.op_type == "Reshape" {
                    let grouped = |id| {
                        let n = g.node(id);
                        n.is_default_domain() && n.op_type == "GroupedMatMul"
                    };
                    if g.value(source).producer().is_some_and(grouped)
                        || g.consumers(out).iter().copied().any(grouped)
                    {
                        continue;
                    }
                }
                if compatible(g, source, out) {
                    g.replace_all_uses(out, source);
                    g.remove_node(id);
                    changed = true;
                }
            } else if let Some(source) = expression::implicit_broadcast(g, node)
                && g.value(source).device.is_none()
                && g.value(out).device.is_none()
                && g.value(out).metadata_props.is_empty()
                && g.value(source).tensor_dtype().is_some()
                && g.value(source).tensor_dtype() == g.value(out).tensor_dtype()
            {
                g.replace_all_uses(out, source);
                g.remove_node(id);
                changed = true;
            } else if node.op_type == "Transpose"
                && let Some((source, perm)) = expression::compose(g, node, &exposed)
            {
                let mut replacement = node.clone().with_inputs(vec![Some(source)]);
                replacement
                    .attributes
                    .insert("perm".into(), Attribute::Ints(perm));
                g.replace_node(id, replacement);
                changed = true;
            }
        }
        // A dead Shape or inner Transpose still counts as a reader until
        // removed. Drop it before checking closure of compound patterns.
        if changed {
            crate::DeadNodeElimination.run(g, ctx)?;
        }
        Ok(())
    }
}

/// Number pure expressions after compound operators have had first refusal.
/// Never hash external tensors or coalesce independently addressable weights.
pub struct ShareExpressions;
impl OptimizationPass for ShareExpressions {
    fn name(&self) -> &str {
        "ShareExpressions"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> Result<()> {
        let exposed = boundary(g);
        let mut canonical = HashMap::new();
        let mut constants = HashMap::new();
        let inputs: HashSet<_> = g.inputs().iter().copied().collect();
        let mut ids: Vec<_> = g.initializers().keys().copied().collect();
        ids.sort_unstable();
        let mut duplicates = Vec::new();
        for id in ids {
            let Some(WeightRef::Inline(t)) = g.initializer(id) else {
                continue;
            };
            if t.name.is_some()
                || t.dtype.bit_size() == 0
                || !t.strings.is_empty()
                || inputs.contains(&id)
                || exposed.contains(&id)
                || g.value(id).name.is_some()
                || t.data.len() > crate::constant_folding::MAX_FOLD_ELEMS * 8
                || t.checked_expected_bytes() != Some(t.data.len())
            {
                continue;
            }
            let first = *constants
                .entry((t.dtype, &t.dims, t.data.as_slice()))
                .or_insert(id);
            if first != id && compatible(g, id, first) {
                canonical.insert(id, first);
                duplicates.push((id, first));
            }
        }
        let mut seen = HashMap::new();
        let mut redundant = Vec::new();
        for id in g
            .topological_order()
            .map_err(|e| OptimizerError::from(vec![e]))?
        {
            let n = g.node(id);
            let [Some(out)] = n.outputs() else { continue };
            if exposed.contains(out) {
                continue;
            }
            let Some(key) = expression::key(g, n, |v| canonical.get(&v).copied().unwrap_or(v))
            else {
                continue;
            };
            let first = *seen.entry(key).or_insert(*out);
            if first != *out && compatible(g, *out, first) {
                canonical.insert(*out, first);
                redundant.push((id, *out, first));
            }
        }
        for (id, out, first) in redundant {
            g.replace_all_uses(out, first);
            g.remove_node(id);
        }
        for (id, first) in duplicates {
            g.replace_all_uses(id, first);
            g.remove_initializer(id);
            g.gc_value_if_orphan(id);
        }
        Ok(())
    }
}
