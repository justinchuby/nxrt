//! Reversible graph edits for disjoint contractions. No weight, subgraph or
//! attribute payload is cloned. The journal owns removed objects until commit.
use super::*;
use crate::IrError;

impl Graph {
    /// Install disjoint replacements on a structurally valid graph. On any
    /// returned error the original nodes, edges, bodies and arena allocation
    /// order remain intact. The optional import is published only on success.
    /// Empty batches have no effect. The caller proves operator semantics.
    /// Each replacement reuses the final member's node slot. Port closure
    /// and orphan collection are independent of the supplied member order.
    pub fn try_replace_node_groups(
        &mut self,
        groups: Vec<(Vec<NodeId>, Node)>,
        import: Option<(&str, u64)>,
    ) -> crate::Result<Vec<NodeId>> {
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        if let Some((domain, version)) = import {
            if version == 0 {
                return Err(IrError::GraphInvalid(vec![
                    GraphError::InvalidOpsetImport {
                        domain: domain.to_owned(),
                        version,
                    },
                ]));
            }
            if let Some(old) = self.opset_import(domain)
                && old != version
            {
                return Err(IrError::GraphExtraction {
                    reason: format!(
                        "convert {domain:?} from opset {old} to {version} before replacing nodes"
                    ),
                });
            }
        }
        let inserted = self.apply_groups::<true>(groups)?;
        if let Some((domain, version)) = import {
            self.ensure_opset_import(domain, version);
        }
        Ok(inserted)
    }

    pub(super) fn apply_groups<const CHECK: bool>(
        &mut self,
        groups: Vec<(Vec<NodeId>, Node)>,
    ) -> crate::Result<Vec<NodeId>> {
        let count = groups.iter().map(|(ids, _)| ids.len()).sum();
        let mut members = HashSet::with_capacity(count);
        for (index, (ids, _)) in groups.iter().enumerate() {
            if ids.is_empty() {
                return Err(IrError::GraphExtraction {
                    reason: format!("replacement group {index} is empty"),
                });
            }
            for &id in ids {
                if !self.nodes.contains(id) || !members.insert(id) {
                    return Err(IrError::GraphExtraction {
                        reason: format!(
                            "missing or repeated source {id:?} in replacement group {index}"
                        ),
                    });
                }
            }
        }
        let ports: HashSet<_> = groups
            .iter()
            .flat_map(|(_, n)| n.input_values().chain(n.output_values()))
            .collect();
        if CHECK {
            // A replacement may not displace an unrelated writer. Such a
            // writer would also be outside the journal on rollback.
            let mut outputs = vec![false; self.values.capacity()];
            for (_, node) in &groups {
                for output in node.output_values() {
                    let Some(written) = outputs.get_mut(output.0 as usize) else {
                        return Err(IrError::UnknownValue(output));
                    };
                    if std::mem::replace(written, true)
                        || self
                            .try_value(output)
                            .and_then(Value::producer)
                            .is_some_and(|id| !members.contains(&id))
                    {
                        return Err(IrError::GraphInvalid(vec![GraphError::DuplicateOutput(
                            output,
                        )]));
                    }
                }
            }
            let captured: HashSet<_> = self
                .captured_inputs_by_node()
                .into_iter()
                .filter(|(id, _)| !members.contains(id))
                .flat_map(|(_, v)| v)
                .collect();
            for &id in groups.iter().flat_map(|(ids, _)| ids) {
                for v in self.node(id).output_values() {
                    if !outputs[v.0 as usize]
                        && (ports.contains(&v)
                            || captured.contains(&v)
                            || self
                                .value(v)
                                .consumers
                                .first_use_where(|(id, _)| !members.contains(&id))
                                .is_some())
                    {
                        return Err(IrError::GraphInvalid(vec![GraphError::MissingProducer(v)]));
                    }
                }
            }
        }
        let issuer = if CHECK {
            self.runtime_artifact_issuer.clone()
        } else {
            None
        };
        let mut bodies = Vec::new();
        if !self.subgraphs.is_empty() {
            let removed = self
                .subgraphs
                .extract_if(|(owner, _), _| members.contains(owner));
            if CHECK {
                bodies.extend(removed);
            } else {
                removed.for_each(drop);
            }
        }
        let mut nodes = Vec::with_capacity(if CHECK { count } else { 0 });
        let mut values = Vec::new();
        let mut starts = Vec::with_capacity(if CHECK { groups.len() } else { 0 });
        let mut inserted = Vec::with_capacity(groups.len());
        for (ids, replacement) in groups {
            if CHECK {
                starts.push(nodes.len());
            }
            // A provider may keep a consumer's slot for a placement plan.
            // Detach the whole group before collecting intermediate values,
            // even when a producer is removed before its final reader.
            if CHECK {
                for &id in &ids {
                    self.disconnect_edges(id);
                }
            }
            for id in ids {
                // The unchecked API promises exact sequential removal,
                // including values still read at each individual removal.
                if !CHECK {
                    self.disconnect_edges(id);
                }
                let node = self.nodes.remove(id).expect("preflighted group");
                for v in node.output_values() {
                    if !ports.contains(&v) {
                        let removed = self.take_orphan(v);
                        if CHECK && let Some(orphan) = removed {
                            values.push((v, orphan));
                        }
                    }
                }
                if CHECK {
                    nodes.push(node);
                }
            }
            inserted.push(self.insert_node(replacement));
        }
        if CHECK && let Err(errors) = self.validate() {
            // Each replacement consumes the last slot freed by its own
            // nonempty group. Reverse that exact LIFO sequence, including
            // tombstones present before this edit. No new values were added.
            for (id, value) in values.into_iter().rev() {
                let restored = self.values.insert(value);
                debug_assert_eq!(restored, id);
            }
            for (id, start) in inserted.into_iter().zip(starts).rev() {
                self.disconnect_edges(id);
                self.nodes.remove(id);
                for node in nodes.drain(start..).rev() {
                    let original = node.id();
                    let restored = self.nodes.insert(node);
                    debug_assert_eq!(restored, original);
                    self.connect_edges(restored);
                }
            }
            self.subgraphs.extend(bodies);
            self.runtime_artifact_issuer = issuer;
            return Err(IrError::GraphInvalid(errors));
        }
        Ok(inserted)
    }
}
