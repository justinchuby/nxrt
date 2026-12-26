//! Fixed tensor bundles. The field list belongs to a logical schema. No
//! allocator identity, physical layout, initializer or feedback policy is
//! encoded in a graph. Each replace defines one immutable version.
use super::*;

const BUNDLE: &str = "TensorBundle";

pub fn bundle_type() -> TypeProto {
    opaque_type(BUNDLE)
}

fn is_bundle(g: &Graph, id: ValueId) -> bool {
    g.try_value(id)
        .and_then(|v| v.declared_type.as_ref())
        .and_then(TypeProto::opaque_type)
        .is_some_and(|t| t.domain == DOMAIN && t.name == BUNDLE)
}

pub(super) fn has_bundle_inputs(g: &Graph) -> bool {
    g.inputs().iter().any(|&id| is_bundle(g, id))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleField {
    pub name: String,
    pub dtype: DataType,
    pub shape: Vec<usize>,
}

/// Logical identity includes the caller's versioned schema name, ordered
/// field names and complete tensor types. Equal byte counts are insufficient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleSpec {
    pub schema: String,
    pub fields: Vec<BundleField>,
}

impl BundleSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema.is_empty() || self.fields.is_empty() {
            return Err("TensorBundle needs a nonempty schema name and at least one field".into());
        }
        let mut names = HashSet::new();
        for field in &self.fields {
            if field.name.is_empty() || !names.insert(&field.name) {
                return Err(format!(
                    "bundle {:?} needs unique nonempty fields, got {:?}",
                    self.schema, field.name
                ));
            }
            let dtype = field.dtype;
            let size = field.shape.iter().try_fold(dtype.byte_size(), |bytes, &n| {
                i64::try_from(n).ok()?;
                bytes.checked_mul(n)
            });
            if dtype.byte_size() == 0 || size.is_none_or(|n| n > isize::MAX as usize) {
                return Err(format!(
                    "bundle {:?} field {:?} needs a byte-addressable tensor with representable fixed shape, got {dtype:?} {:?}",
                    self.schema, field.name, field.shape
                ));
            }
        }
        Ok(())
    }

    /// Report the first differing part without dumping an entire model signature.
    pub fn check_compatible(&self, other: &Self) -> Result<(), String> {
        if self.schema != other.schema {
            return Err(format!(
                "expected schema {:?}, got {:?}",
                self.schema, other.schema
            ));
        }
        if self.fields.len() != other.fields.len() {
            return Err(format!(
                "expected {} fields, got {}",
                self.fields.len(),
                other.fields.len()
            ));
        }
        for (index, (expected, actual)) in self.fields.iter().zip(&other.fields).enumerate() {
            if expected != actual {
                return Err(format!(
                    "field {index} requires {expected:?}, got {actual:?}"
                ));
            }
        }
        Ok(())
    }

    pub fn attributes(&self) -> [(String, Attribute); 2] {
        [
            (
                "schema".into(),
                Attribute::String(self.schema.as_bytes().to_vec()),
            ),
            (
                "fields".into(),
                Attribute::Strings(
                    self.fields
                        .iter()
                        .map(|f| f.name.as_bytes().to_vec())
                        .collect(),
                ),
            ),
        ]
    }
}

#[derive(Debug)]
pub enum BundleOp {
    Read {
        node: NodeId,
        state: ValueId,
        outputs: Vec<ValueId>,
    },
    Replace {
        node: NodeId,
        state: ValueId,
        values: Vec<ValueId>,
        next: ValueId,
    },
}

#[derive(Debug)]
pub struct BundlePlan {
    ops: Vec<BundleOp>,
    pub(super) schema: NativeSchema,
}

impl BundlePlan {
    pub fn operations(&self) -> &[BundleOp] {
        &self.ops
    }
    pub fn version(&self, id: ValueId) -> Option<NativeStateVersion> {
        self.schema.version(id)
    }
    pub fn spec(&self, id: ValueId) -> Option<&BundleSpec> {
        self.schema.bundle_spec(id)
    }
}

fn resolve(g: &Graph, n: &Node, ids: &[ValueId]) -> Result<BundleSpec, String> {
    let (Some(schema), Some(Attribute::Strings(names))) = (
        n.attr("schema").and_then(Attribute::as_str),
        n.attr("fields"),
    ) else {
        return Err("declare a UTF-8 schema and ordered fields".into());
    };
    if n.attributes.len() != 2 || names.len() != ids.len() {
        return Err(format!(
            "expected only schema and fields, with one field per tensor, got {} fields for {} tensors",
            names.len(),
            ids.len()
        ));
    }
    let mut fields = Vec::with_capacity(ids.len());
    for (name, &id) in names.iter().zip(ids) {
        let name = std::str::from_utf8(name)
            .map_err(|_| "use UTF-8 field names")?
            .to_owned();
        let t = g.value(id);
        let shape = t.tensor_shape().and_then(|s| crate::as_static_shape(s));
        let Some((dtype, shape)) = t.tensor_dtype().zip(shape) else {
            return Err(format!(
                "field {name:?} at {id:?} requires a fixed typed tensor, declare complete ValueInfo"
            ));
        };
        fields.push(BundleField { name, dtype, shape });
    }
    let spec = BundleSpec {
        schema: schema.to_owned(),
        fields,
    };
    spec.validate()?;
    Ok(spec)
}

pub fn inspect_bundles(g: &Graph) -> Result<BundlePlan, String> {
    require_scope(g)?;
    if g.opset_import(DOMAIN) != Some(VERSION) || g.ir_version.is_none_or(|v| v < 14) {
        return Err(format!(
            "TensorBundle needs {DOMAIN} opset {VERSION} and IR >= 14, got {:?} and {:?}",
            g.opset_import(DOMAIN),
            g.ir_version
        ));
    }
    let mut plan = BundlePlan {
        ops: Vec::new(),
        schema: NativeSchema::default(),
    };
    for ids in [g.inputs(), g.outputs()] {
        let mut names = HashSet::new();
        for &id in ids {
            let name = g.value(id).name.as_deref().unwrap_or_default();
            if name.is_empty() || !names.insert(name) {
                return Err(format!(
                    "give each public port a unique nonempty name, got {name:?} at {id:?}"
                ));
            }
        }
    }
    for &id in g.inputs() {
        if is_bundle(g, id) {
            plan.schema.lineage.insert(
                id,
                NativeStateVersion {
                    root: id,
                    updated: false,
                },
            );
        }
    }
    if plan.schema.lineage.is_empty() {
        return Err("declare at least one opaque TensorBundle graph input".into());
    }
    for id in g
        .topological_order()
        .map_err(|e| format!("invalid bundle dependencies: {e:?}"))?
    {
        let n = g.node(id);
        if n.domain() != DOMAIN {
            if n.input_values()
                .chain(n.output_values())
                .any(|v| is_bundle(g, v))
            {
                return Err(format!(
                    "{id:?} {} uses opaque state directly, use StateRead or StateReplace",
                    n.op_type
                ));
            }
            continue;
        }
        let invalid = || {
            format!(
                "{id:?} invalid {DOMAIN}::{} at opset {VERSION}, use StateRead(state) or StateReplace(state, fields...) with complete nonoptional ports",
                n.op_type
            )
        };
        if !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.version.is_some_and(|v| v != VERSION as i64)
            || n.inputs().iter().chain(n.outputs()).any(Option::is_none)
        {
            return Err(invalid());
        }
        let mut inputs = n.input_values();
        let state = inputs.next().ok_or_else(invalid)?;
        let root = plan.version(state).ok_or_else(invalid)?.root;
        let op = match n.op_type.as_str() {
            "StateRead" if n.inputs().len() == 1 => BundleOp::Read {
                node: id,
                state,
                outputs: n.output_values().collect(),
            },
            "StateReplace" if n.outputs().len() == 1 => {
                let next = n.output_values().next().ok_or_else(invalid)?;
                if !is_bundle(g, next) || plan.schema.lineage.contains_key(&next) {
                    return Err(invalid());
                }
                plan.schema.lineage.get_mut(&state).unwrap().updated = true;
                plan.schema.lineage.insert(
                    next,
                    NativeStateVersion {
                        root,
                        updated: false,
                    },
                );
                BundleOp::Replace {
                    node: id,
                    state,
                    values: inputs.collect(),
                    next,
                }
            }
            _ => return Err(invalid()),
        };
        let operands = match &op {
            BundleOp::Read { outputs, .. } => outputs,
            BundleOp::Replace { values, .. } => values,
        };
        let spec = resolve(g, n, operands).map_err(|e| format!("{id:?} {}: {e}", n.op_type))?;
        if let Some(expected) = plan.schema.specs.get(&root) {
            if let Err(reason) = expected.check_compatible(&spec) {
                return Err(format!(
                    "{id:?} {} changes the schema of {root:?}, {}",
                    n.op_type, reason
                ));
            }
        } else {
            plan.schema.specs.insert(root, spec);
        }
        plan.ops.push(op);
    }
    for (id, v) in g.values().iter() {
        if v.declared_type
            .as_ref()
            .and_then(TypeProto::opaque_type)
            .is_some()
            && (plan.spec(id).is_none() || g.is_initializer(id))
        {
            return Err(format!(
                "unresolved opaque value {id:?}, use a typed TensorBundle input or successor with a complete schema and no initializer"
            ));
        }
    }
    Ok(plan)
}

/// Admission retains the original graph and the exact proof as one value.
pub struct NativeBundleGraph {
    graph: Graph,
    plan: BundlePlan,
}

pub struct BundleTensorGraph {
    pub graph: Graph,
    pub plan: BundlePlan,
    pub ports: HashMap<ValueId, Vec<ValueId>>,
}

impl NativeBundleGraph {
    pub fn new(graph: Graph) -> Result<Self, String> {
        let plan = inspect_bundles(&graph)?;
        Ok(Self { graph, plan })
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn plan(&self) -> &BundlePlan {
        &self.plan
    }

    /// Project each version to its own tuple. Identity edges preserve public
    /// names, aliasing of field sources and independent readers of old versions.
    pub fn lower(self) -> Result<BundleTensorGraph, String> {
        let Self { mut graph, plan } = self;
        let mut used = graph
            .values()
            .values()
            .filter_map(|v| v.name.clone())
            .collect::<HashSet<_>>();
        let mut serial = 0usize;
        let mut ports = HashMap::new();
        let versions = graph
            .inputs()
            .iter()
            .copied()
            .filter(|&id| plan.version(id).is_some())
            .chain(plan.ops.iter().filter_map(|op| match op {
                BundleOp::Replace { next, .. } => Some(*next),
                _ => None,
            }))
            .collect::<Vec<_>>();
        for id in versions {
            let fields = plan
                .spec(id)
                .expect("checked version")
                .fields
                .iter()
                .map(|f| {
                    let name = loop {
                        let name = format!("state_field_{serial}");
                        serial += 1;
                        if used.insert(name.clone()) {
                            break name;
                        }
                    };
                    graph.create_named_value(
                        name,
                        f.dtype,
                        crate::static_shape(f.shape.iter().copied()),
                    )
                })
                .collect::<Vec<_>>();
            ports.insert(id, fields);
        }
        for op in &plan.ops {
            let (node, inputs, outputs) = match op {
                BundleOp::Read {
                    node,
                    state,
                    outputs,
                } => (*node, &ports[state], outputs),
                BundleOp::Replace {
                    node, values, next, ..
                } => (*node, values, &ports[next]),
            };
            for (i, (&input, &output)) in inputs.iter().zip(outputs).enumerate() {
                let identity = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
                if i == 0 {
                    graph.replace_node(node, identity);
                } else {
                    graph.insert_node(identity);
                }
            }
        }
        let expand = |ids: &[ValueId]| {
            let mut flat = Vec::new();
            for id in ids {
                if let Some(fields) = ports.get(id) {
                    flat.extend_from_slice(fields);
                } else {
                    flat.push(*id);
                }
            }
            flat
        };
        graph.set_inputs(expand(graph.inputs()));
        graph.set_outputs(expand(graph.outputs()));
        for &id in ports.keys() {
            graph.gc_value_if_orphan(id);
        }
        graph.remove_opset_import(DOMAIN);
        graph
            .validate()
            .map_err(|e| format!("invalid bundle tensor export: {e:?}"))?;
        Ok(BundleTensorGraph { graph, plan, ports })
    }
}
