//! Workflow bindings select a successor for each writer. The graph owns
//! qualified types and lineage, including any unselected descendants.
use super::*;
use nxrt_ir::state::NativeStateVersion;
use nxrt_metadata::QualifiedOpaqueType;
use std::collections::HashMap;

pub(super) struct Boundary<'a> {
    graph: &'a Graph,
    inputs: BTreeMap<&'a str, ValueId>,
    outputs: BTreeMap<&'a str, ValueId>,
    versions: HashMap<ValueId, NativeStateVersion>,
}

impl<'a> Boundary<'a> {
    pub(super) fn new(
        name: &str,
        graph: &'a Graph,
        inputs: BTreeMap<&'a str, ValueId>,
        outputs: BTreeMap<&'a str, ValueId>,
    ) -> Result<Self> {
        let versions = nxrt_ir::state::kv_schema_lineage(graph)
            .map_err(|e| invalid(format_args!("component {name:?} opaque graph: {e}")))?;
        Ok(Self {
            graph,
            inputs,
            outputs,
            versions,
        })
    }

    fn port(
        &self,
        ports: &BTreeMap<&str, ValueId>,
        name: &str,
        ty: &QualifiedOpaqueType,
        path: &str,
    ) -> Result<ValueId> {
        let id = *ports.get(name).ok_or_else(|| {
            invalid(format_args!(
                "{path} requires opaque port {name:?}, check the graph signature"
            ))
        })?;
        let actual = self
            .graph
            .value(id)
            .declared_type
            .as_ref()
            .and_then(|t| t.opaque_type());
        if !actual.is_some_and(|t| t.domain == ty.domain && t.name == ty.name) {
            return Err(invalid(format_args!(
                "{path} expects {}::{} on {name:?}, graph declares {actual:?}",
                ty.domain, ty.name
            )));
        }
        Ok(id)
    }
}

pub(super) fn check(
    program: &str,
    workflow: &WorkflowSpec,
    boundaries: &BTreeMap<String, Boundary<'_>>,
) -> Result<()> {
    if boundaries.is_empty() && workflow.slot_groups.is_empty() {
        return Ok(());
    }
    let mut bound = BTreeSet::new();
    for (group, declaration) in &workflow.slot_groups {
        for (slot, spec) in &declaration.binding.slots {
            for (component, binding) in &spec.bindings {
                let path = format!(
                    "{program}.slot_groups.{group}.binding.slots.{slot}.bindings.{component}"
                );
                let graph = boundaries.get(component.as_str()).ok_or_else(|| {
                    invalid(format_args!(
                        "{path} requires an opaque graph input, check the component and port type"
                    ))
                })?;
                let input = graph.port(&graph.inputs, &binding.input, &spec.value_type, &path)?;
                bound.insert((component.as_str(), input));
                if let Some(name) = &binding.successor {
                    let output = graph.port(&graph.outputs, name, &spec.value_type, &path)?;
                    if output == input
                        || graph.versions.get(&output).is_none_or(|v| v.root != input)
                    {
                        return Err(invalid(format_args!(
                            "{path} cannot publish {name:?}, choose a state output descended from input {:?}",
                            binding.input
                        )));
                    }
                } else if graph
                    .versions
                    .get(&input)
                    .ok_or_else(|| {
                        invalid(format_args!(
                            "{path} cannot resolve the state lineage of {:?}",
                            binding.input
                        ))
                    })?
                    .updated
                {
                    return Err(invalid(format_args!(
                        "{path} advances input {:?}, select an explicit successor",
                        binding.input
                    )));
                }
            }
        }
    }
    for component in workflow.invoked_components() {
        if let Some(graph) = boundaries.get(component.as_str()) {
            for (&name, &id) in &graph.inputs {
                if !bound.contains(&(component.as_str(), id)) {
                    return Err(invalid(format_args!(
                        "{program} invokes {component:?} without a slot for opaque input {name:?}, add a slot_groups binding"
                    )));
                }
            }
        }
    }
    Ok(())
}
