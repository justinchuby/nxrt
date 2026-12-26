//! Workflow bindings select a successor for each writer. The graph owns
//! qualified types and lineage, including any unselected descendants.
use super::*;
use nxrt_ir::state::NativeSchema;
use nxrt_metadata::QualifiedOpaqueType;

pub(super) struct Boundary<'a> {
    graph: &'a Graph,
    inputs: BTreeMap<&'a str, ValueId>,
    outputs: BTreeMap<&'a str, ValueId>,
    schema: NativeSchema,
}

impl<'a> Boundary<'a> {
    pub(super) fn new(
        name: &str,
        graph: &'a Graph,
        inputs: BTreeMap<&'a str, ValueId>,
        outputs: BTreeMap<&'a str, ValueId>,
    ) -> Result<Self> {
        let schema = nxrt_ir::state::native_schema(graph)
            .map_err(|e| invalid(format_args!("component {name:?} opaque graph: {e}")))?;
        Ok(Self {
            graph,
            inputs,
            outputs,
            schema,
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
            let mut bundle = None;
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
                if let Some(actual) = graph.schema.bundle_spec(input) {
                    if spec.initializer != nxrt_metadata::SlotInitializer::Required {
                        return Err(invalid(format_args!(
                            "{path} needs a complete TensorBundle, use initializer required"
                        )));
                    }
                    let expected = bundle.get_or_insert(actual);
                    if let Err(reason) = expected.check_compatible(actual) {
                        return Err(invalid(format_args!(
                            "{path} cannot share the bundle, {reason}"
                        )));
                    }
                }
                bound.insert((component.as_str(), input));
                if let Some(name) = &binding.successor {
                    let output = graph.port(&graph.outputs, name, &spec.value_type, &path)?;
                    if output == input
                        || graph.schema.version(output).is_none_or(|v| v.root != input)
                    {
                        return Err(invalid(format_args!(
                            "{path} cannot publish {name:?}, choose a state output descended from input {:?}",
                            binding.input
                        )));
                    }
                } else if graph
                    .schema
                    .version(input)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        state::{BundleField, BundleSpec},
    };

    fn reader(names: [&str; 2]) -> Result<Graph> {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 3,
            max_inline_bytes: 0,
        });
        let state = g.bundle_input(
            "prior",
            BundleSpec {
                schema: "example.pair.v1".into(),
                fields: names
                    .map(|name| BundleField {
                        name: name.into(),
                        dtype: DataType::Float32,
                        shape: vec![1.into()],
                    })
                    .into(),
            },
        )?;
        let fields = state.read(&mut g.ops())?;
        g.output("first", &fields[0])?;
        g.finish()
    }

    fn boundary(g: &Graph) -> Result<Boundary<'_>> {
        Boundary::new(
            "reader",
            g,
            BTreeMap::from([("prior", g.inputs()[0])]),
            BTreeMap::new(),
        )
    }

    #[test]
    fn shared_slots_need_matching_field_order_and_a_seed() -> Result<()> {
        let mut workflow: WorkflowSpec = serde_json::from_value(serde_json::json!({
            "components": {},
            "slot_groups": {"group": {"binding": {"slots": {"memory": {
                "value_type": {"domain":"pkg.nxrt.state", "name":"TensorBundle"},
                "initializer":"required",
                "bindings":{"a":{"input":"prior"}, "b":{"input":"prior"}}
            }}}}}
        }))
        .unwrap();
        let a = reader(["h", "c"])?;
        let b = reader(["c", "h"])?;
        let mut bindings =
            BTreeMap::from([("a".into(), boundary(&a)?), ("b".into(), boundary(&b)?)]);
        assert!(
            check("main", &workflow, &bindings)
                .unwrap_err()
                .to_string()
                .contains("field 0")
        );
        bindings.insert("b".into(), boundary(&a)?);
        check("main", &workflow, &bindings)?;
        workflow
            .slot_groups
            .get_mut("group")
            .unwrap()
            .binding
            .slots
            .get_mut("memory")
            .unwrap()
            .initializer = nxrt_metadata::SlotInitializer::Empty;
        assert!(check("main", &workflow, &bindings).is_err());
        Ok(())
    }
}
