//! Shape-invariant tensor bundles. The field list belongs to a logical schema. No
//! allocator identity, physical layout, initializer or feedback policy is
//! encoded in a graph. Each replace defines one immutable version.
use super::*;

const BUNDLE: &str = "TensorBundle";

pub fn bundle_type() -> TypeProto {
    opaque_type(BUNDLE)
}

pub(super) fn is_bundle(g: &Graph, id: ValueId) -> bool {
    g.try_value(id)
        .and_then(|v| v.declared_type.as_ref())
        .and_then(TypeProto::opaque_type)
        .is_some_and(|t| t.domain == DOMAIN && t.name == BUNDLE)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleField {
    pub name: String,
    pub dtype: DataType,
    pub shape: crate::Shape,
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
            let size = field
                .shape
                .iter()
                .try_fold(dtype.byte_size(), |bytes, &dim| match dim {
                    Dim::Static(n) => {
                        i64::try_from(n).ok()?;
                        bytes.checked_mul(n)
                    }
                    Dim::Symbolic(_) => Some(bytes),
                });
            if dtype.byte_size() == 0 || size.is_none_or(|n| n > isize::MAX as usize) {
                return Err(format!(
                    "bundle {:?} field {:?} needs a byte-addressable tensor with representable shape, got {dtype:?} {:?}",
                    self.schema, field.name, field.shape
                ));
            }
        }
        Ok(())
    }

    /// Compare signatures across graphs. Symbol IDs are local. Renaming must
    /// preserve every equality, including those between different fields.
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
        if self.fields == other.fields {
            return Ok(());
        }
        let mut forward = HashMap::new();
        let mut reverse = HashMap::new();
        for (index, (expected, actual)) in self.fields.iter().zip(&other.fields).enumerate() {
            if expected.name != actual.name
                || expected.dtype != actual.dtype
                || expected.shape.len() != actual.shape.len()
                || !expected
                    .shape
                    .iter()
                    .zip(&actual.shape)
                    .all(|(&a, &b)| match (a, b) {
                        (Dim::Symbolic(x), Dim::Symbolic(y)) => {
                            *forward.entry(x).or_insert(y) == y
                                && *reverse.entry(y).or_insert(x) == x
                        }
                        _ => a == b,
                    })
            {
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

#[derive(Debug, Clone)]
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
        let shape = t.tensor_shape().cloned();
        let Some((dtype, shape)) = t.tensor_dtype().zip(shape) else {
            return Err(format!(
                "field {name:?} at {id:?} requires a ranked typed tensor, declare complete ValueInfo"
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

/// The shared walker visits every node in dependency order. Only bundle
/// roots and their checked replacements enter this part of the lineage.
pub(super) fn inspect_op(
    g: &Graph,
    id: NodeId,
    schema: &mut NativeSchema,
) -> Result<BundleOp, String> {
    let n = g.node(id);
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
    let root = schema.version(state).ok_or_else(invalid)?.root;
    let op = match n.op_type.as_str() {
        "StateRead" if n.inputs().len() == 1 => BundleOp::Read {
            node: id,
            state,
            outputs: n.output_values().collect(),
        },
        "StateReplace" if n.outputs().len() == 1 => {
            let next = n.output_values().next().ok_or_else(invalid)?;
            if !is_bundle(g, next) || schema.lineage.contains_key(&next) {
                return Err(invalid());
            }
            schema.lineage.get_mut(&state).unwrap().updated = true;
            schema.lineage.insert(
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
    if let Some(expected) = schema.specs.get(&root) {
        if expected != &spec {
            // Within one graph the IDs have meaning. A renamed symbol
            // could detach a write from a caller's batch constraint.
            let reason = expected
                .check_compatible(&spec)
                .err()
                .unwrap_or_else(|| "preserve the original dimension symbols".into());
            return Err(format!(
                "{id:?} {} changes the schema of {root:?}, {}",
                n.op_type, reason
            ));
        }
    } else {
        schema.specs.insert(root, spec);
    }
    Ok(op)
}

/// Identity edges preserve public names, repeated operands and earlier
/// readers. Ordinary tensor IDs stay valid across both state projections.
pub(super) fn project(
    graph: &mut Graph,
    plan: &NativeStatePlan,
    used: &mut HashSet<String>,
) -> HashMap<ValueId, Vec<ValueId>> {
    let mut serial = 0usize;
    let mut ports = HashMap::new();
    let versions = graph
        .inputs()
        .iter()
        .copied()
        .filter(|&id| plan.schema().bundle_spec(id).is_some())
        .chain(plan.bundle_ops().iter().filter_map(|op| match op {
            BundleOp::Replace { next, .. } => Some(*next),
            _ => None,
        }))
        .collect::<Vec<_>>();
    for id in versions {
        let fields = plan
            .schema()
            .bundle_spec(id)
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
                graph.create_named_value(name, f.dtype, f.shape.clone())
            })
            .collect::<Vec<_>>();
        ports.insert(id, fields);
    }
    for op in plan.bundle_ops() {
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
    ports
}
