//! Resolve logical feedback against the final component's public ports.
//! No inference from spelling, order or equal tensor geometry.
use super::*;
use nxrt_ir::state::{KvBinding, KvPlan};
use nxrt_metadata::{StateKind, StatePortRole, StateUpdate, TensorDimension};
use std::num::NonZeroUsize;

impl ComponentArtifact {
    /// Resolve bounded append and fixed KV declarations for guarded tensor execution.
    /// The IDs belong only to this graph. An empty list means no such
    /// declarations. The runtime still proves the actual writer and readers.
    pub fn kv_feedback(&self) -> Result<Vec<KvBinding>> {
        self.validate_local_contract("KV feedback")?;
        resolve(&self.graph, &self.state_groups)
    }

    /// Resolve the portable tensor feedback profile for externally visible ports.
    /// A structural miss leaves the original graph available for ordinary execution.
    pub fn kv_plan(&self) -> Result<Option<KvPlan>> {
        Ok(nxrt_ir::state::recognize_kv(
            &self.graph,
            &self.kv_feedback()?,
        ))
    }
}

fn kv_update(group: &DecoderStateGroup) -> Option<StateUpdate> {
    match (group.kind, group.update.as_ref()) {
        (StateKind::FullAttention, Some(update @ (StateUpdate::Append | StateUpdate::Replace))) => {
            Some(update.clone())
        }
        _ => None,
    }
}

fn resolve(graph: &Graph, groups: &[DecoderStateGroup]) -> Result<Vec<KvBinding>> {
    let mut result = Vec::new();
    for group in groups {
        let Some(update) = kv_update(group) else {
            continue;
        };
        let append = update == StateUpdate::Append;
        let fail = |why: &str| {
            invalid(format_args!(
                "KV group {:?} {why}, declare one bounded FP32 key and value per layer with matching capacities on axis 2",
                group.name
            ))
        };
        if group.sequence_axis != append.then_some(2) || group.ports.is_empty() {
            return Err(fail(
                "requires feedback ports and sequence axis 2 only for append semantics",
            ));
        }
        let mut layers = BTreeMap::new();
        for port in &group.ports {
            if !matches!(
                (append, &port.recurrence),
                (true, ShapeRecurrence::Bounded { axis: 2, .. })
                    | (false, ShapeRecurrence::Invariant)
            ) || port.contract.shape.len() != 4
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
            let extent = |port: &nxrt_metadata::DecoderStatePort| {
                if append {
                    port.maximum_extent
                } else if let TensorDimension::Fixed(n) = port.contract.shape[2] {
                    usize::try_from(n).ok()
                } else {
                    None
                }
            };
            let capacity = extent(k)
                .filter(|_| extent(k) == extent(v))
                .and_then(NonZeroUsize::new)
                .ok_or_else(|| fail("has inconsistent or missing bounds"))?;
            let names = |k: &str, v: &str, ports: &[ValueId]| -> Result<_> {
                Ok([
                    ComponentArtifact::named_port(graph, k, ports)?,
                    ComponentArtifact::named_port(graph, v, ports)?,
                ])
            };
            result.push(KvBinding {
                past: names(&k.input, &v.input, graph.inputs())?,
                present: Some(names(&k.output, &v.output, graph.outputs())?),
                capacity,
            });
        }
    }
    Ok(result)
}
