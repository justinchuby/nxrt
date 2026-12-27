//! Tensor bundles with invariant shapes or explicit, proven appends.
//! Each replacement defines an immutable version. Allocation, physical
//! layout, initialization and feedback policy live outside the graph.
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
    /// Whether every field can be sized without any runtime dimension bindings.
    pub fn has_static_shapes(&self) -> bool {
        self.fields
            .iter()
            .all(|field| crate::is_fully_static(&field.shape))
    }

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
    let append = n.op_type == "StateReplace" && n.attr("append_axis").is_some();
    if n.attributes.len() != 2 + usize::from(append) || names.len() != ids.len() {
        return Err(format!(
            "expected schema, fields and optional append_axis on StateReplace, with one field per tensor, got {} fields for {} tensors",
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
    if let BundleOp::Replace { next, .. } = op {
        if let Some(axis) = n.attr("append_axis") {
            let fail = || {
                format!(
                    "{id:?} StateReplace append_axis requires one field from Concat(StateRead(input), public step) on the declared symbolic axis, with the same schema and unchanged other dimensions"
                )
            };
            let axis = usize::try_from(axis.as_int().ok_or_else(fail)?).map_err(|_| fail())?;
            let append = prove_append(
                g,
                state,
                schema.bundle_spec(state).ok_or_else(fail)?,
                &spec,
                operands,
                axis,
            )
            .ok_or_else(fail)?;
            schema.appends.insert(next, append);
            schema.specs.insert(next, spec);
            return Ok(op);
        }
        if schema.bundle_append(state).is_some() {
            return Err(format!(
                "{id:?} cannot replace an appended tensor again, publish the new version and bind it to a subsequent invocation"
            ));
        }
    }
    if let Some(expected) = schema.bundle_spec(state) {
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

/// The step is an ordinary graph input. Its concrete extent determines
/// how much this output version advances, independently of any KV readers.
#[derive(Debug, Clone, Copy)]
pub struct BundleAppend {
    pub axis: usize,
    pub step: ValueId,
}

impl NativeStateGraph {
    /// Every result is a proven direct append. No tensor consumer, other
    /// effect or unobserved computation can be skipped by a storage-only run.
    pub fn only_bundle_appends(&self) -> bool {
        let graph = self.graph();
        let schema = self.plan().schema();
        if graph.outputs().is_empty() || self.plan().kv().is_some() {
            return false;
        }
        let mut covered = HashSet::new();
        let mut inputs = HashSet::new();
        for &output in graph.outputs() {
            let Some(append) = schema.bundle_append(output) else {
                return false;
            };
            let root = schema.version(output).expect("proven append").root;
            // One growing axis across all compatible readers and writers.
            let field = &schema.bundle_spec(root).expect("proven bundle").fields[0];
            if field
                .shape
                .iter()
                .enumerate()
                .any(|(i, dim)| i != append.axis && !dim.is_static())
            {
                return false;
            }
            inputs.extend([root, append.step]);
            let replace = graph.value(output).producer().expect("StateReplace");
            let joined = graph.node(replace).inputs()[1].expect("append field");
            let concat = graph.value(joined).producer().expect("proven Concat");
            let old = graph.node(concat).inputs()[0].expect("prior field");
            let read = graph.value(old).producer().expect("proven StateRead");
            covered.extend([read, concat, replace]);
        }
        covered.len() == graph.nodes().len() && inputs.len() == graph.inputs().len()
    }
}

// Admission is structural. A symbol change alone never authorizes growth.
// A single direct append is enough for a whole batch of new observations.
fn prove_append(
    g: &Graph,
    state: ValueId,
    prior: &BundleSpec,
    next: &BundleSpec,
    values: &[ValueId],
    axis: usize,
) -> Option<BundleAppend> {
    let [value] = values else { return None };
    if !g.value(state).is_graph_input()
        || g.value(*value).is_graph_input()
        || g.is_initializer(*value)
    {
        return None;
    }
    let cat = g.node(producer(g, *value, "Concat").ok()?);
    let [Some(old), Some(step)] = cat.inputs() else {
        return None;
    };
    let input = g.value(*step);
    if cat.attributes.len() != 1
        || usize::try_from(cat.attr("axis")?.as_int()?).ok()? != axis
        || !input.is_graph_input()
        || input.producer().is_some()
        || g.is_initializer(*step)
        || g.value(*old).is_graph_input()
        || g.is_initializer(*old)
    {
        return None;
    }
    let read = g.node(g.value(*old).producer()?);
    if read.domain() != DOMAIN
        || read.op_type != "StateRead"
        || read.inputs() != [Some(state)]
        || read.outputs() != [Some(*old)]
    {
        return None;
    }
    prior.check_compatible(next).ok()?;
    let [field] = prior.fields.as_slice() else {
        return None;
    };
    let after = &next.fields[0].shape;
    let delta = input.tensor_shape()?;
    let Dim::Symbolic(before) = *field.shape.get(axis)? else {
        return None;
    };
    let Dim::Symbolic(total) = after[axis] else {
        return None;
    };
    if total == before
        || delta.len() != field.shape.len()
        || input.tensor_dtype()? != field.dtype
        || delta.contains(&Dim::Symbolic(total))
        || field
            .shape
            .iter()
            .enumerate()
            .any(|(i, &dim)| i != axis && (dim != after[i] || dim != delta[i]))
    {
        return None;
    }
    Some(BundleAppend { axis, step: *step })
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
        super::lower::project_fields(graph, node, inputs, outputs);
    }
    ports
}
