//! Resolve logical ownership once, before consulting a provider.
use crate::{ComponentImplementation, OpaquePortBinding, WorkflowStoragePolicy, WorkflowView};
use std::collections::BTreeMap;

/// Owned, checked group declarations plus a component-to-slot index.
/// Each port is stored once, under its owning slot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedOpaqueSlots {
    groups: BTreeMap<String, crate::StateGroupContract<crate::OpaqueStateBinding>>,
    /// Component -> logical slot -> containing group.
    index: BTreeMap<String, BTreeMap<String, String>>,
}

impl ResolvedOpaqueSlots {
    pub fn groups(
        &self,
    ) -> &BTreeMap<String, crate::StateGroupContract<crate::OpaqueStateBinding>> {
        &self.groups
    }

    pub fn components(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn bindings<'a>(
        &'a self,
        component: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a OpaquePortBinding)> {
        self.index
            .get(component)
            .into_iter()
            .flatten()
            .map(move |(id, group)| {
                (
                    id.as_str(),
                    &self.groups[group].binding.slots[id].bindings[component],
                )
            })
    }
}

impl crate::WorkflowSpec {
    /// Includes both explicit tensor carries and managed opaque values.
    pub fn has_state(&self) -> bool {
        !self.state.is_empty() || !self.slot_groups.is_empty()
    }

    /// Resolve consistency dependencies across both graph interfaces.
    pub(crate) fn group_recovery(&self, group: &str) -> Option<&crate::StateRecovery> {
        self.slot_groups
            .get(group)
            .map(|g| &g.recovery)
            .or_else(|| {
                self.serving
                    .as_ref()?
                    .state_service
                    .groups
                    .get(group)
                    .map(|g| &g.recovery)
            })
    }

    pub(crate) fn uses_slots(&self, component: &str) -> bool {
        self.slot_groups.values().any(|g| {
            g.binding
                .slots
                .values()
                .any(|slot| slot.bindings.contains_key(component))
        })
    }
}

impl<'a> WorkflowView<'a> {
    pub(crate) fn resolve_slots(self) -> Result<ResolvedOpaqueSlots, String> {
        let w = self.program;
        let mut resolved = ResolvedOpaqueSlots::default();
        if w.slot_groups.is_empty() {
            return Ok(resolved);
        }
        if w.storage_policy == WorkflowStoragePolicy::PrivateHost {
            return Err("private_host requires a stateless workflow, remove slot_groups or use reusable storage".into());
        }
        let mut slots = BTreeMap::new();
        let mut ports = BTreeMap::new();
        for (group, g) in &w.slot_groups {
            let path = format!("slot_groups.{group}");
            if group.trim().is_empty() || g.binding.slots.is_empty() {
                return Err(format!(
                    "{path} requires a group name and at least one slot"
                ));
            }
            if w.serving
                .as_ref()
                .is_some_and(|s| s.state_service.groups.contains_key(group))
            {
                return Err(format!(
                    "{path} conflicts with serving.state_service.groups.{group}"
                ));
            }
            for other in &g.recovery.coordinate_with {
                if w.group_recovery(other).is_none() {
                    return Err(format!(
                        "{path}.recovery.coordinate_with references unknown slot group {other:?}"
                    ));
                }
            }
            for (id, slot) in &g.binding.slots {
                let path = format!("{path}.binding.slots.{id}");
                if let Some(first) = slots.insert(id.as_str(), path.clone()) {
                    return Err(format!("{first} and {path} both own slot {id:?}"));
                }
                if id.trim().is_empty()
                    || slot.value_type.domain.trim().is_empty()
                    || slot.value_type.name.trim().is_empty()
                    || slot.bindings.is_empty()
                {
                    return Err(format!(
                        "{path} requires a slot name, qualified opaque type and component bindings"
                    ));
                }
                let domain = format!("state:{id}");
                if w.state.contains_key(id) || w.effects.contains_key(&domain) {
                    return Err(format!(
                        "{path} conflicts with workflow state or effects for {domain}"
                    ));
                }
                for (component, binding) in &slot.bindings {
                    let path = format!("{path}.bindings.{component}");
                    let c = self
                        .components
                        .get(component)
                        .ok_or_else(|| format!("{path} references an unknown component"))?;
                    if component.trim().is_empty()
                        || !matches!(
                            c.implementation,
                            ComponentImplementation::Graph | ComponentImplementation::Onnx { .. }
                        )
                        || c.application_overridable
                        || c.row_scope.is_some()
                        || w.manifest.prefill_cache_components.contains(component)
                        || w.manifest.exact_cache_components.contains(component)
                    {
                        return Err(format!(
                            "{path} requires a named graph without component caching, overrides or private row state"
                        ));
                    }
                    for (direction, name, tensors) in [
                        ("input", Some(&binding.input), &c.ports.inputs),
                        ("successor", binding.successor.as_ref(), &c.ports.outputs),
                    ] {
                        let Some(name) = name else { continue };
                        let source = format!("{path}.{direction}");
                        if name.trim().is_empty() || tensors.contains_key(name) {
                            return Err(format!(
                                "{source} requires a named opaque port, check components.{component}.ports for {name:?}"
                            ));
                        }
                        if let Some(first) =
                            ports.insert((component, direction, name), source.clone())
                        {
                            return Err(format!("{first} and {source} both bind {name:?}"));
                        }
                    }
                    resolved
                        .index
                        .entry(component.clone())
                        .or_default()
                        .insert(id.clone(), group.clone());
                }
            }
        }
        for (name, c) in self.components {
            for effect in &c.effects {
                if effect
                    .strip_prefix("state:")
                    .is_some_and(|id| slots.contains_key(id))
                {
                    return Err(format!(
                        "components.{name}.effects conflicts with slot effect {effect}"
                    ));
                }
            }
        }
        resolved.groups = w.slot_groups.clone();
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use crate::{WorkflowNode, WorkflowSpec, lowering::compile_workflow};

    const PROGRAM: &str = r#"
components:
  write: {implementation: {kind: graph}}
  read: {implementation: {kind: graph}}
slot_groups:
  context:
    binding:
      slots:
        history:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            write: {input: old, successor: new}
            read: {input: visible}
steps:
  - {kind: invoke, component: write}
  - {kind: invoke, component: read}
"#;

    #[test]
    fn workflow_orders_implicit_access_without_tensor_feeds() {
        let w: WorkflowSpec = serde_yaml::from_str(PROGRAM).unwrap();
        let mut metadata = crate::InferenceMetadata::default();
        metadata.pipeline = Some(crate::PipelineSpec {
            workflow: w.clone(),
            additional_workflows: Default::default(),
        });
        crate::validate_metadata(&metadata).unwrap();
        let plan = compile_workflow(w.view()).unwrap();
        let WorkflowNode::Sequence { nodes } = plan.graph() else {
            panic!()
        };
        let mut current = &plan.initial_effects()["state:history"];
        for node in nodes {
            let WorkflowNode::Invoke {
                inputs,
                outputs,
                effects,
                ..
            } = node
            else {
                panic!()
            };
            assert!(inputs.is_empty() && outputs.is_empty());
            let t = &effects["state:history"];
            assert_eq!(current, &t.consumes);
            assert_ne!(current, &t.produces);
            current = &t.produces;
        }
        assert_eq!(nodes.len(), 2);
    }

    #[test]
    fn one_plan_resolves_mixed_cycles_and_keeps_the_graph_abi() {
        let opaque: WorkflowSpec = serde_yaml::from_str(PROGRAM).unwrap();
        let mut tensor: crate::InferenceMetadata = serde_yaml::from_str(include_str!(
            "../../../examples/inference_metadata/catalogue/20-qwen3_5-hybrid-speculative-decoding.yaml"
        )).unwrap();
        tensor
            .speculative
            .as_mut()
            .unwrap()
            .rollback_state
            .insert("history".into());
        let w = &mut tensor.pipeline.as_mut().unwrap().workflow;
        w.components.extend(opaque.components);
        w.slot_groups = opaque.slot_groups;
        let groups = &mut w.serving.as_mut().unwrap().state_service.groups;
        groups
            .get_mut("causal_conv")
            .unwrap()
            .recovery
            .coordinate_with = ["context".to_owned()].into();
        w.slot_groups
            .get_mut("context")
            .unwrap()
            .recovery
            .coordinate_with = ["causal_conv".to_owned()].into();
        crate::validate_metadata(&tensor).unwrap();
        let w = &mut tensor.pipeline.as_mut().unwrap().workflow;
        let compiled = compile_workflow(w.view()).unwrap();
        let plan = compiled.state_plan();
        assert_eq!(
            plan.recovery_groups(["context"]).unwrap(),
            ["context", "causal_conv"].into()
        );
        assert_eq!(
            plan.recovery_groups(["causal_conv"]).unwrap(),
            ["context", "causal_conv"].into()
        );
        assert!(plan.tensor_group("context").is_none());
        let opaque = plan.opaque_slots();
        assert_eq!(
            opaque
                .bindings("write")
                .next()
                .unwrap()
                .1
                .successor
                .as_deref(),
            Some("new")
        );
        assert!(
            opaque
                .bindings("read")
                .next()
                .unwrap()
                .1
                .successor
                .is_none()
        );
        assert!(opaque.bindings("unknown").next().is_none());
        w.slot_groups.clear();
        let errors = crate::validate_metadata(&tensor).unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| e.contains("unknown workflow state 'history'")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("requires recovery with unknown group 'context'")),
            "{errors:?}"
        );
        assert_eq!(plan.recovery_groups(["context"]).unwrap().len(), 2);
    }

    #[test]
    fn reject_ambiguous_or_unsafe_opaque_declarations() {
        let mut w: WorkflowSpec = serde_yaml::from_str(PROGRAM).unwrap();
        let slots = &mut w.slot_groups.get_mut("context").unwrap().binding.slots;
        slots.insert("duplicate".into(), slots["history"].clone());
        let err = compile_workflow(w.view()).unwrap_err();
        assert!(
            err.contains("slots.history.bindings.read.input")
                && err.contains("slots.duplicate.bindings.read.input"),
            "{err}"
        );
        for (from, to, reason) in [
            (
                "context:",
                "context:\n    recovery: {coordinate_with: [unknown]}",
                "unknown slot group",
            ),
            (
                "component: read",
                "component: read, inputs: {visible: x}",
                "as a tensor",
            ),
            (
                "component: write",
                "component: write, outputs: {new: x}",
                "as a tensor",
            ),
            (
                "components:",
                "storage_policy: private_host\ncomponents:",
                "private_host",
            ),
            (
                "components:",
                "manifest: {exact_cache_components: [read]}\ncomponents:",
                "caching",
            ),
            ("input: old", "input: ''", "named opaque port"),
        ] {
            let w: WorkflowSpec = serde_yaml::from_str(&PROGRAM.replace(from, to)).unwrap();
            let err = compile_workflow(w.view()).unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
        for change in ["", "layout: BNSH", "initializer: zero_tensor"] {
            assert!(
                serde_yaml::from_str::<WorkflowSpec>(
                    &PROGRAM.replace("initializer: empty", change)
                )
                .is_err()
            );
        }
    }
}
