//! Resolve logical feedback against the final component's public ports.
//! No inference from spelling, order or equal tensor geometry.
use super::*;
use nxrt_ir::state::{KvFeedback, KvOp, KvPlan};
use nxrt_metadata::{StateKind, StatePortRole, StateUpdate};
use std::num::NonZeroUsize;

impl ComponentArtifact {
    /// Resolve bounded append declarations for guarded tensor execution.
    /// The IDs belong only to this graph. An empty list means no such
    /// declarations. The runtime still proves the actual writer and readers.
    pub fn kv_feedback(&self) -> Result<Vec<KvFeedback>> {
        self.validate_local_contract("KV feedback")?;
        resolve(&self.graph, &self.state_groups)
    }

    /// Consume a v1 graph after writing the experimental variant. Preserve
    /// public IDs, roles and original weight references in the portable
    /// component. Retain the returned plan for guards on concrete inputs.
    pub fn expand_kv(self) -> Result<(Self, KvPlan)> {
        let (component, plan) = self.map_preserving_interface("KV expansion", |graph| {
            nxrt_ir::state::expand_kv(graph).map_err(invalid)
        })?;
        component.validate_local_contract("expanded KV")?;
        check(&component.graph, &component.state_groups, &plan)?;
        Ok((component, plan))
    }
}

fn is_append(group: &DecoderStateGroup) -> bool {
    group.kind == StateKind::FullAttention && group.update == Some(StateUpdate::Append)
}

fn resolve(graph: &Graph, groups: &[DecoderStateGroup]) -> Result<Vec<KvFeedback>> {
    let mut result = Vec::new();
    for group in groups {
        if !is_append(group) {
            continue;
        }
        let fail = |why: &str| {
            invalid(format_args!(
                "KV group {:?} {why}, declare one bounded FP32 key and value per layer with matching capacities on axis 2",
                group.name
            ))
        };
        if group.sequence_axis != Some(2) || group.ports.is_empty() {
            return Err(fail("has no sequence-axis-2 feedback"));
        }
        let mut layers = BTreeMap::new();
        for port in &group.ports {
            if !matches!(port.recurrence, ShapeRecurrence::Bounded { axis: 2, .. })
                || port.contract.shape.len() != 4
                || port.contract.dtype != crate::io::dtype_name(DataType::Float32)
            {
                return Err(fail("has an unsupported port contract"));
            }
            let lane = match port.role {
                Some(StatePortRole::Key) => 0,
                Some(StatePortRole::Value) => 1,
                _ => return Err(fail("needs explicit Key and Value roles")),
            };
            let pair = layers.entry(port.layer).or_insert([None, None]);
            if pair[lane].replace(port).is_some() {
                return Err(fail("duplicates a role in one layer"));
            }
        }
        for [k, v] in layers.into_values() {
            let (Some(k), Some(v)) = (k, v) else {
                return Err(fail("has an incomplete layer"));
            };
            let capacity = k
                .maximum_extent
                .filter(|_| k.maximum_extent == v.maximum_extent)
                .and_then(NonZeroUsize::new)
                .ok_or_else(|| fail("has inconsistent or missing bounds"))?;
            let names = |k: &str, v: &str, ports: &[ValueId]| -> Result<_> {
                Ok([
                    ComponentArtifact::named_port(graph, k, ports)?,
                    ComponentArtifact::named_port(graph, v, ports)?,
                ])
            };
            result.push(KvFeedback {
                past: names(&k.input, &v.input, graph.inputs())?,
                present: names(&k.output, &v.output, graph.outputs())?,
                capacity,
            });
        }
    }
    Ok(result)
}

/// A model may make no cross-call promises at all. When it does, each KV
/// promise must agree with the wire schema, even for equal-shaped layers.
pub(super) fn check(graph: &Graph, groups: &[DecoderStateGroup], plan: &KvPlan) -> Result<()> {
    if groups.is_empty() {
        return Ok(());
    }
    let mut roots = BTreeMap::new();
    for &op in plan.operations() {
        match op {
            KvOp::Import { pair, capacity } => {
                roots.insert(pair, (pair, capacity));
            }
            KvOp::Append { past, next, .. } => {
                let root = roots
                    .get(&past)
                    .copied()
                    .ok_or_else(|| invalid("missing KV parent"))?;
                roots.insert(next, root);
            }
            KvOp::Attention { .. } => (),
        }
    }
    let state_ports = roots.keys().flatten().copied().collect::<BTreeSet<_>>();
    for group in groups.iter().filter(|g| !is_append(g)) {
        for port in &group.ports {
            let input = ComponentArtifact::named_port(graph, &port.input, graph.inputs())?;
            let output = ComponentArtifact::named_port(graph, &port.output, graph.outputs())?;
            if state_ports.contains(&input) || state_ports.contains(&output) {
                return Err(invalid(format_args!(
                    "group {:?} must declare append semantics for experimental KV ports",
                    group.name
                )));
            }
        }
    }
    for binding in resolve(graph, groups)? {
        if roots.get(&binding.present) != Some(&(binding.past, binding.capacity.get())) {
            return Err(invalid(format_args!(
                "KV feedback {binding:?} disagrees with the experimental parent or capacity"
            )));
        }
    }
    Ok(())
}
