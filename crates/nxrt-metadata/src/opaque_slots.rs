//! Resolve logical ownership once, before consulting a provider.
use crate::{ComponentImplementation, OpaquePortBinding, WorkflowStoragePolicy, WorkflowView};
use std::collections::BTreeMap;

/// Component, then logical slot. Ports borrow the original declaration.
pub type SlotBindings<'a> = BTreeMap<&'a str, BTreeMap<&'a str, &'a OpaquePortBinding>>;

impl crate::WorkflowSpec {
    /// Includes both explicit tensor carries and managed opaque values.
    pub fn has_state(&self) -> bool {
        !self.state.is_empty() || !self.slot_groups.is_empty()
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
    pub fn slot_bindings(self) -> Result<SlotBindings<'a>, String> {
        let w = self.program;
        let mut resolved = SlotBindings::new();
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
                if !w.slot_groups.contains_key(other) {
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
                    resolved.entry(component).or_default().insert(id, binding);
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
    fn reject_ambiguous_or_unsafe_opaque_declarations() {
        let mut w: WorkflowSpec = serde_yaml::from_str(PROGRAM).unwrap();
        let slots = &mut w.slot_groups.get_mut("context").unwrap().binding.slots;
        slots.insert("duplicate".into(), slots["history"].clone());
        let err = w.view().slot_bindings().unwrap_err();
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
