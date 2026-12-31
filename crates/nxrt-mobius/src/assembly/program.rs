//! Portable programs bound to final graph products. Resolve again after
//! relocation or rewriting. A signature never authorizes execution.
use super::{ModelArtifact, ModelAssembly, Result, invalid, validate_initializers};
use nxrt_ir::{DataType, Graph, ValueId, graph_rewrite::InitializerResolver};
use nxrt_metadata::program::{resolve::*, *};
use std::collections::BTreeSet;

struct Facts<'a>(Names<Signature>, &'a dyn Environment);
impl Environment for Facts<'_> {
    fn driver(&self, id: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
        self.1.driver(id, view, programs)
    }
    fn host(&self, id: &str, parameters: &Parameters) -> Outcome<Signature> {
        self.1.host(id, parameters)
    }
    fn extension(&self, id: &str, parameters: &Parameters) -> Outcome<()> {
        self.1.extension(id, parameters)
    }
    fn protocol(&self, id: &str, output: &Output) -> Outcome<()> {
        self.1.protocol(id, output)
    }

    fn graph(&self, key: &str, path: &str) -> Outcome<Signature> {
        self.0.get(key).cloned().ok_or_else(|| {
            Issue::Invalid(format!("supply graph {key} at {path} before publication"))
        })
    }
}

pub fn tensor_type(dtype: DataType, dims: &[nxrt_ir::Dim]) -> Outcome<TensorType> {
    let dtype = dtype_from_ir(dtype).ok_or_else(|| {
        Issue::Invalid(format!(
            "unsupported type {dtype:?}, declare a concrete tensor type"
        ))
    })?;
    let shape = dims
        .iter()
        .map(|d| match d {
            nxrt_ir::Dim::Static(n) => Dim::Fixed(*n as u64),
            nxrt_ir::Dim::Symbolic(id) => Dim::Symbol(id.0.to_string()),
        })
        .collect();
    Ok(TensorType { dtype, shape })
}

fn ports(graph: &Graph, key: &str, ids: &[ValueId]) -> Result<(Names<TensorType>, Names<ValueId>)> {
    let mut ordinary = Names::new();
    let mut state = Names::new();
    for &id in ids {
        let value = graph
            .try_value(id)
            .ok_or_else(|| invalid(format!("component {key} missing port {id:?}")))?;
        let name = value
            .name
            .as_ref()
            .filter(|n| !n.is_empty())
            .ok_or_else(|| invalid(format!("component {key} unnamed port {id:?}")))?;
        if ordinary.contains_key(name) || state.contains_key(name) {
            return Err(invalid(format!("component {key} duplicate port {name}")));
        }
        if value
            .declared_type
            .as_ref()
            .and_then(|t| t.opaque_type())
            .is_some()
        {
            state.insert(name.clone(), id);
        } else {
            let (Some(d), Some(s)) = (value.tensor_dtype(), value.tensor_shape()) else {
                return Err(invalid(format!(
                    "component {key}.{name} requires a known tensor rank and dtype"
                )));
            };
            ordinary.insert(name.clone(), tensor_type(d, s).map_err(invalid)?);
        }
    }
    Ok((ordinary, state))
}

fn signature(
    key: &str,
    graph: &Graph,
    c: &Component,
    doc: &Document,
    bundles: &mut Names<nxrt_ir::state::BundleSpec>,
) -> Result<Signature> {
    let (inputs, opaque) = ports(graph, key, graph.inputs())?;
    let (outputs, successors) = ports(graph, key, graph.outputs())?;
    let mut signature = Signature {
        defaults: overridable_inputs(graph),
        inputs,
        outputs,
        ..Default::default()
    };
    if opaque.is_empty() && successors.is_empty() {
        return Ok(signature);
    }
    if opaque.len() != c.slots().len() {
        return Err(invalid(format!("components.{key}: bind all opaque inputs")));
    }
    let schema = nxrt_ir::state::native_schema(graph).map_err(invalid)?;
    for (slot, port) in c.slots() {
        let path = format!("components.{key}.slots.{slot}");
        let id = *opaque
            .get(&port.input)
            .ok_or_else(|| invalid(format!("{path} missing opaque input {}", port.input)))?;
        let ty = graph
            .value(id)
            .declared_type
            .as_ref()
            .and_then(|t| t.opaque_type())
            .ok_or_else(|| invalid(format!("{path} requires an opaque input")))?;
        let declaration = &doc.state[slot];
        let opaque_type = format!("{}.{}", ty.domain, ty.name);
        if declaration.r#type != opaque_type {
            return Err(invalid(format!(
                "{path} graph declares {opaque_type}, expected {}",
                declaration.r#type
            )));
        }
        if declaration.initial == Initial::Zero
            && !schema
                .bundle_spec(id)
                .is_some_and(|s| s.has_static_shapes())
        {
            return Err(invalid(format!(
                "{path} needs a fixed bundle for zero initialization"
            )));
        }
        if declaration.initial == Initial::Empty
            && schema.bundle_spec(id).is_some()
            && schema.empty_bundle_shape(id).is_none()
        {
            return Err(invalid(format!(
                "{path} requires an explicit initial bundle"
            )));
        }
        if let Some(spec) = schema.bundle_spec(id) {
            if let Some(expected) = bundles.get(slot) {
                expected
                    .check_compatible(spec)
                    .map_err(|reason| invalid(format!("{path} incompatible bundle: {reason}")))?;
            } else {
                bundles.insert(slot.clone(), spec.clone());
            }
        }
        if let Some(name) = &port.successor {
            let next = *successors
                .get(name)
                .ok_or_else(|| invalid(format!("{path} missing successor {name}")))?;
            if next == id || schema.version(next).is_none_or(|v| v.root != id) {
                return Err(invalid(format!(
                    "{path} successor {name} must descend from {}",
                    port.input
                )));
            }
        } else if schema.version(id).is_none_or(|v| v.updated) {
            return Err(invalid(format!(
                "{path} advances state, select an explicit successor"
            )));
        }
        signature.state_inputs.insert(
            port.input.clone(),
            Transition {
                opaque_type,
                successor: port.successor.clone(),
            },
        );
    }
    Ok(signature)
}
impl<W: InitializerResolver> ModelAssembly<W> {
    /// Validate every graph in the selected product, including non-default
    /// programs. No serializer, execution provider or model registry is involved.
    pub fn finish_program(
        self,
        checked: CheckedDocument,
    ) -> Result<ModelArtifact<W, ResolvedPackage>> {
        self.finish_program_in(checked, &EmptyEnvironment)
    }

    /// Resolve host capabilities in the caller's environment. Graph facts
    /// always come from the supplied final components, including peer entries.
    pub fn finish_program_in(
        self,
        checked: CheckedDocument,
        environment: &dyn Environment,
    ) -> Result<ModelArtifact<W, ResolvedPackage>> {
        if self.metadata.is_some() {
            return Err(invalid(
                "conflicting metadata declarations, supply one checked program document",
            ));
        }
        let doc = checked.document();
        let product = ModelArtifact {
            components: self.components,
            metadata: None::<ResolvedPackage>,
            assets: self.assets,
        };
        let mut members = BTreeSet::new();
        for name in product.assets.keys() {
            if !nxrt_metadata::schema::is_package_artifact_path(name) {
                return Err(invalid(format!("invalid package asset path {name:?}")));
            }
            members.insert(name.as_str());
        }
        let mut signatures = Names::new();
        let mut bundles = Names::new();
        for (id, entry) in product.components() {
            let Some(c @ Component::Graph { graph: path, .. }) = doc.components.get(id) else {
                return Err(invalid(format!(
                    "graph component {id:?} absent from the declaration"
                )));
            };
            if !members.insert(path.as_str()) {
                return Err(invalid(format!(
                    "component {id} collides with another package member at {path}"
                )));
            }
            let graph = entry.component.graph();
            validate_initializers(id, graph, entry.weights.as_ref())?;
            entry.component.validate_local_contract(id)?;
            signatures.insert(id.into(), signature(id, graph, c, doc, &mut bundles)?);
        }
        let metadata = checked
            .resolve(&Facts(signatures, environment))
            .map_err(invalid)?;
        Ok(ModelArtifact {
            metadata: Some(metadata),
            ..product
        })
    }
}

pub fn overridable_inputs(graph: &Graph) -> BTreeSet<String> {
    graph
        .overridable_initializer_inputs()
        .filter_map(|id| graph.value(id).name.clone())
        .collect()
}
pub fn dtype_from_ir(d: DataType) -> Option<Dtype> {
    Some(match d {
        DataType::Float32 => Dtype::Float32,
        DataType::Uint8 => Dtype::Uint8,
        DataType::Int8 => Dtype::Int8,
        DataType::Uint16 => Dtype::Uint16,
        DataType::Int16 => Dtype::Int16,
        DataType::Int32 => Dtype::Int32,
        DataType::Int64 => Dtype::Int64,
        DataType::String => Dtype::String,
        DataType::Bool => Dtype::Bool,
        DataType::Float16 => Dtype::Float16,
        DataType::Float64 => Dtype::Float64,
        DataType::Uint32 => Dtype::Uint32,
        DataType::Uint64 => Dtype::Uint64,
        DataType::Complex64 => Dtype::Complex64,
        DataType::Complex128 => Dtype::Complex128,
        DataType::BFloat16 => Dtype::Bfloat16,
        DataType::Float8E4M3FN => Dtype::Float8e4m3fn,
        DataType::Float8E4M3FNUZ => Dtype::Float8e4m3fnuz,
        DataType::Float8E5M2 => Dtype::Float8e5m2,
        DataType::Float8E5M2FNUZ => Dtype::Float8e5m2fnuz,
        DataType::Uint4 => Dtype::Uint4,
        DataType::Int4 => Dtype::Int4,
        DataType::Float4E2M1 => Dtype::Float4e2m1,
        DataType::Float8E8M0 => Dtype::Float8e8m0,
        DataType::Uint2 => Dtype::Uint2,
        DataType::Int2 => Dtype::Int2,
        _ => return None,
    })
}

/// Author an explicitly requested single invocation without inferring roles.
/// Mutable and opaque interfaces require an explicit transition declaration.
pub fn direct_program(entry: &str, key: &str, path: &str, graph: &Graph) -> Result<Document> {
    let (inputs, opaque) = ports(graph, key, graph.inputs())?;
    let (outputs, state) = ports(graph, key, graph.outputs())?;
    if !opaque.is_empty() || !state.is_empty() {
        return Err(invalid(
            "opaque graph ports require explicit state bindings",
        ));
    }
    let mut invoke = Invoke {
        component: key.into(),
        inputs: Names::new(),
        outputs: Names::new(),
    };
    let mut p = Program {
        inputs: Names::new(),
        outputs: Names::new(),
        constants: Names::new(),
        body: vec![],
        publication: Publication::CommitOnly,
    };
    for (name, t) in inputs {
        invoke
            .inputs
            .insert(name.clone(), Operand::Name(name.clone()));
        p.inputs.insert(
            name,
            Input {
                dtype: t.dtype,
                shape: t.shape,
                default: None,
                present_as: None,
            },
        );
    }
    let mut index = 0;
    for (name, t) in outputs {
        let local = loop {
            let candidate = format!("result_{index}");
            index += 1;
            if !p.inputs.contains_key(&candidate) {
                break candidate;
            }
        };
        invoke.outputs.insert(name.clone(), local.clone());
        p.outputs.insert(
            name.clone(),
            Output {
                dtype: t.dtype,
                shape: t.shape,
                family: Family::Materialized,
                optional: false,
                protocol: None,
            },
        );
        p.body.push(Step::Emit(Emit {
            output: name,
            value: Some(Operand::Name(local)),
            mode: Mode::Replace,
            axis: None,
            parameters: None,
        }));
    }
    p.body.insert(0, Step::Invoke(invoke));
    Ok(Document {
        schema_version: Revision::V3,
        default: Some(entry.into()),
        programs: Names::from([(entry.into(), p)]),
        components: Names::from([(
            key.into(),
            Component::Graph {
                graph: path.into(),
                slots: Names::new(),
            },
        )]),
        functions: Names::new(),
        interfaces: Names::new(),
        state: Names::new(),
        groups: Names::new(),
        extensions: Names::new(),
    })
}

/// Provide two ordinary entry points over one graph. Only the initial
/// invocation can omit the requested overridable graph inputs. The explicit
/// entry remains available to feed any later caller-owned values.
pub fn initializer_entry(
    document: &mut Document,
    graph: &Graph,
    source: &str,
    entry: &str,
    names: &BTreeSet<String>,
) -> Result<()> {
    if document.programs.contains_key(entry) {
        return Err(invalid(format!(
            "program {entry} already exists, choose a fresh entry name"
        )));
    }
    let mut program = document
        .programs
        .get(source)
        .ok_or_else(|| invalid(format!("missing source program {source}")))?
        .clone();
    let Some(Step::Invoke(invoke)) = program.body.first_mut() else {
        return Err(invalid("initializer entry requires a direct graph program"));
    };
    let available = overridable_inputs(graph);
    for key in names {
        if !available.contains(key)
            || invoke.inputs.remove(key) != Some(Operand::Name(key.clone()))
            || program.inputs.remove(key).is_none()
        {
            return Err(invalid(format!(
                "{source}.inputs.{key} requires an overridable initializer on the matching graph input"
            )));
        }
    }
    document.programs.insert(entry.into(), program);
    document.default = Some(entry.into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::ComponentArtifact;
    use nxrt_loader::WeightStore;
    use std::sync::Arc;
    fn fixture(width: usize) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("result_0", DataType::Float32, vec![width.into()]);
        graph.add_input(x);
        graph.add_output(x);
        graph
    }
    fn build(width: usize) -> ModelAssembly<WeightStore> {
        ModelAssembly::new(
            "core",
            ComponentArtifact::from_graph(fixture(width)),
            Arc::new(WeightStore::new()),
        )
    }
    fn checked(doc: Document) -> CheckedDocument {
        doc.check(Limits::default()).unwrap()
    }
    #[test]
    fn direct_and_reopened_declarations_match() -> Result<()> {
        let doc = direct_program("predict", "core", "graphs/core.onnx", &fixture(3))?;
        let text = serde_json::to_string(&doc).unwrap();
        let direct = build(3).finish_program(checked(doc))?;
        let reloaded = build(3).finish_program(parse(&text, Limits::default()).unwrap())?;
        let a = direct.metadata().unwrap();
        let b = reloaded.metadata().unwrap();
        assert_eq!(a.declaration().document(), b.declaration().document());
        assert_eq!(
            a.program("predict").unwrap().types,
            b.program("predict").unwrap().types
        );
        assert_eq!(direct.primary_id(), "core");
        Ok(())
    }
    #[test]
    fn assembly_rejects_stale_shapes_missing_peers_and_collisions() -> Result<()> {
        let mut doc = direct_program("predict", "core", "graphs/core.onnx", &fixture(3))?;
        assert!(build(4).finish_program(checked(doc.clone())).is_err());
        assert!(
            build(3)
                .asset("graphs/core.onnx", vec![1u8].into())?
                .finish_program(checked(doc.clone()))
                .is_err()
        );
        let peer = direct_program("side", "other", "other.onnx", &fixture(4))?;
        doc.programs.extend(peer.programs);
        doc.components.extend(peer.components);
        let err = build(3).finish_program(checked(doc)).err().unwrap();
        assert!(err.to_string().contains("other.onnx"));
        Ok(())
    }
}
