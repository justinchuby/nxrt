//! Workflow bindings select a successor for each writer. The graph owns
//! qualified types and lineage, including any unselected descendants.
use super::*;
use nxrt_ir::state::NativeSchema;
use nxrt_metadata::{QualifiedOpaqueType, SlotInitializer};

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
                let actual = graph.schema.bundle_spec(input);
                if spec.initializer == SlotInitializer::Zero
                    && !actual.is_some_and(|b| b.has_static_shapes())
                {
                    return Err(invalid(format_args!(
                        "{path} needs a fixed-shape TensorBundle for zero initialization, use initializer required for an explicit value"
                    )));
                }
                if let Some(actual) = actual {
                    if spec.initializer == SlotInitializer::Empty
                        && graph.schema.empty_bundle_shape(input).is_none()
                    {
                        return Err(invalid(format_args!(
                            "{path} needs a complete TensorBundle, use initializer required or zero for fixed shapes"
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

    fn set_initializer(workflow: &mut WorkflowSpec, init: SlotInitializer) {
        let group = workflow.slot_groups.get_mut("group").unwrap();
        group.binding.slots.get_mut("memory").unwrap().initializer = init;
    }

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
    fn empty_append_slot_needs_concrete_non_history_axes() -> Result<()> {
        let mut workflow: WorkflowSpec = serde_json::from_value(serde_json::json!({
            "components": {},
            "slot_groups": {"group": {"binding": {"slots": {"memory": {
                "value_type": {"domain":"pkg.nxrt.state", "name":"TensorBundle"},
                "initializer":"empty",
                "bindings":{"step":{"input":"prior", "successor":"next"}}
            }}}}}
        }))
        .unwrap();
        for dynamic in [false, true] {
            let mut g = GraphBuilder::new(Limits {
                max_nodes: 8,
                max_inline_bytes: 64,
            });
            let batch = if dynamic {
                g.symbol("batch")?
            } else {
                2.into()
            };
            let p = g.symbol("previous")?;
            let state = g.bundle_input(
                "prior",
                BundleSpec {
                    schema: "example.events.v1".into(),
                    fields: vec![BundleField {
                        name: "events".into(),
                        dtype: DataType::Int32,
                        shape: vec![batch, p],
                    }],
                },
            )?;
            let step = g.input("step", DataType::Int32, vec![batch, 1.into()])?;
            let mut op = g.ops();
            let old = state.read(&mut op)?;
            let all = op.onnx(
                "Concat",
                &[(&old[0]).into(), (&step).into()],
                &[("axis", nxrt_ir::Attribute::Int(1))],
            )?;
            g.bundle_append_output("next", &state, 1, &all)?;
            let graph = g.finish()?;
            let mut ports = boundary(&graph)?;
            ports.outputs.insert("next", graph.outputs()[0]);
            let bindings = BTreeMap::from([("step".into(), ports)]);
            set_initializer(&mut workflow, SlotInitializer::Zero);
            assert!(
                check("main", &workflow, &bindings)
                    .unwrap_err()
                    .to_string()
                    .contains("fixed-shape")
            );
            set_initializer(&mut workflow, SlotInitializer::Empty);
            let result = check("main", &workflow, &bindings);
            if dynamic {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("initializer required")
                );
            } else {
                result?;
            }
        }
        Ok(())
    }

    #[test]
    fn shared_slots_need_matching_field_order_and_an_explicit_initializer() -> Result<()> {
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
        set_initializer(&mut workflow, SlotInitializer::Empty);
        assert!(check("main", &workflow, &bindings).is_err());
        set_initializer(&mut workflow, SlotInitializer::Zero);
        check("main", &workflow, &bindings)?;
        Ok(())
    }
}
