//! Schema validation for the first native FP32 KV profile. A domain import
//! selects semantics. A caller bound supplies a limit, never a transition.
use super::*;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeKvInput {
    pub input: ValueId,
    pub capacity: NonZeroUsize,
}

mod requirements;
pub use requirements::{KvEmptyError, KvHistory, KvRequirements};

fn cache(graph: &Graph, id: ValueId) -> Result<KvSource, String> {
    let value = graph.value(id);
    if !value
        .declared_type
        .as_ref()
        .and_then(TypeProto::opaque_type)
        .is_some_and(|t| t.domain == DOMAIN && t.name == "KVCache")
        || graph.is_initializer(id)
    {
        return Err(error(format!(
            "value {id:?} ({:?}) requires opaque({DOMAIN}, KVCache) without an initializer",
            value.name
        )));
    }
    Ok(KvSource::Native(id))
}

/// Inspect this scope even when an author omitted a required domain import.
pub fn uses_state_domain(g: &Graph) -> bool {
    g.opset_import(DOMAIN).is_some()
        || g.nodes().values().any(|n| n.domain() == DOMAIN)
        || g.values().values().any(|v| {
            v.declared_type
                .as_ref()
                .and_then(TypeProto::opaque_type)
                .is_some_and(|t| t.domain == DOMAIN)
        })
}

/// A proven native version refers to the graph input it descends from.
/// A read alone never creates a new version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeStateVersion {
    pub root: ValueId,
    pub updated: bool,
}

impl KvPlan {
    /// Project graph-local lineage from the same validated effects used for
    /// execution. Tensor-only histories have no native graph value identity.
    pub fn native_lineage(&self) -> HashMap<ValueId, NativeStateVersion> {
        let mut versions = HashMap::new();
        for op in self.source_operations() {
            match op {
                KvOp::Import {
                    state: KvSource::Native(root),
                    ..
                } => {
                    versions.insert(
                        root,
                        NativeStateVersion {
                            root,
                            updated: false,
                        },
                    );
                }
                KvOp::Update {
                    past: KvSource::Native(parent),
                    next: KvSource::Native(child),
                    ..
                } => {
                    let previous = versions.get_mut(&parent).expect("validated source order");
                    previous.updated = true;
                    let root = previous.root;
                    versions.insert(
                        child,
                        NativeStateVersion {
                            root,
                            updated: false,
                        },
                    );
                }
                _ => {}
            }
        }
        versions
    }
}

/// Check an author's graph before a request or capacity policy exists.
/// Only the ONNX dimension range applies here. No executable plan escapes.
pub fn validate_native_schema(graph: &Graph) -> Result<(), String> {
    if bundle::has_bundle_inputs(graph) {
        inspect_bundles(graph).map(drop)
    } else {
        inspect_kv_schema(graph).map(drop)
    }
}

#[derive(Debug, Default)]
pub struct NativeSchema {
    pub(super) lineage: HashMap<ValueId, NativeStateVersion>,
    pub(super) specs: HashMap<ValueId, BundleSpec>,
}

impl NativeSchema {
    pub fn version(&self, id: ValueId) -> Option<NativeStateVersion> {
        self.lineage.get(&id).copied()
    }

    pub fn bundle_spec(&self, id: ValueId) -> Option<&BundleSpec> {
        self.specs.get(&self.version(id)?.root)
    }
}

/// Check an authored graph and return the version relationships for binding
/// validation without choosing a runtime capacity or lowering the graph.
pub fn native_schema(graph: &Graph) -> Result<NativeSchema, String> {
    if bundle::has_bundle_inputs(graph) {
        Ok(inspect_bundles(graph)?.schema)
    } else {
        Ok(NativeSchema {
            lineage: inspect_kv_schema(graph)?.native_lineage(),
            specs: HashMap::new(),
        })
    }
}

fn inspect_kv_schema(graph: &Graph) -> Result<KvPlan, String> {
    let inputs = graph
        .inputs()
        .iter()
        .filter_map(|&input| {
            graph
                .try_value(input)?
                .declared_type
                .as_ref()?
                .opaque_type()?;
            Some(NativeKvInput {
                input,
                capacity: NonZeroUsize::new(i64::MAX as usize).unwrap(),
            })
        })
        .collect::<Vec<_>>();
    inspect_kv(graph, &inputs)
}

/// Resolve the native graph without rewriting any operators or ports.
/// Check all state uses, including retained intermediates and extra outputs.
/// A validated graph can still be declined by a particular EP.
pub fn inspect_kv(graph: &Graph, inputs: &[NativeKvInput]) -> Result<KvPlan, String> {
    if graph.opset_import(DOMAIN) != Some(VERSION) || graph.ir_version.is_none_or(|v| v < 14) {
        return Err(format!(
            "expected {DOMAIN} opset {VERSION} and IR >= 14, got {:?} and {:?}. Rebuild the model with native opaque KVCache inputs and outputs.",
            graph.opset_import(DOMAIN),
            graph.ir_version
        ));
    }
    require_scope(graph)?;
    let mut bounds = HashMap::new();
    for input in inputs {
        if input.capacity.get() > i64::MAX as usize {
            return Err(error(format!(
                "KVCache input {:?} capacity {} exceeds the ONNX dimension range",
                input.input, input.capacity
            )));
        }
        if !graph
            .try_value(input.input)
            .is_some_and(|v| v.is_graph_input())
            || bounds.insert(input.input, input.capacity.get()).is_some()
        {
            return Err(error(format!(
                "bind each live KVCache graph input once, invalid or duplicate input {:?}",
                input.input
            )));
        }
        cache(graph, input.input)?;
    }
    let mut ops = Vec::new();
    let mut versions = HashSet::new();
    for &id in graph.inputs() {
        if graph
            .value(id)
            .declared_type
            .as_ref()
            .and_then(TypeProto::opaque_type)
            .is_none()
        {
            continue;
        }
        let state = cache(graph, id)?;
        let capacity = bounds.get(&id).copied().ok_or_else(|| {
            error(format!(
                "missing capacity for KVCache input {id:?} ({:?}), bind its logical limit",
                graph.value(id).name
            ))
        })?;
        versions.insert(id);
        ops.push(KvOp::Import { state, capacity });
    }
    if versions.is_empty() {
        return Err(error("no KVCache input, declare the opaque graph boundary"));
    }
    let mut output_names = HashSet::new();
    for &id in graph.outputs() {
        let name = graph.value(id).name.as_deref().unwrap_or_default();
        if name.is_empty() || !output_names.insert(name) {
            return Err(error(format!(
                "give output {id:?} a unique nonempty name, got {name:?}"
            )));
        }
    }
    for id in graph
        .topological_order()
        .map_err(|e| error(format!("invalid state dependencies: {e:?}")))?
    {
        let n = graph.node(id);
        if n.domain() != DOMAIN {
            if n.input_values().any(|v| versions.contains(&v)) {
                return Err(error(format!(
                    "{id:?} {} consumes opaque state outside {DOMAIN}, use a typed reader",
                    n.op_type
                )));
            }
            continue;
        }
        let malformed = || {
            error(format!(
                "{id:?} invalid {DOMAIN}::{} at opset {VERSION}, use KVAppend(state,K,V) or KVAttention(Q,state,mask?) with one output and no attributes",
                n.op_type
            ))
        };
        if !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.version.is_some_and(|version| version != VERSION as i64)
            || !n.attributes.is_empty()
        {
            return Err(malformed());
        }
        let [Some(output)] = n.outputs() else {
            return Err(malformed());
        };
        let output = *output;
        let read = |value: ValueId| {
            if !versions.contains(&value) {
                return Err(error(format!(
                    "{id:?} {} requires an earlier KVCache definition for port {value:?}",
                    n.op_type
                )));
            }
            Ok(KvSource::Native(value))
        };
        let op = match (n.op_type.as_str(), n.inputs()) {
            ("KVAppend", [Some(parent), Some(k), Some(v)]) => {
                let past = read(*parent)?;
                let next = cache(graph, output)?;
                versions.insert(output);
                KvOp::Update {
                    past,
                    next,
                    step: [*k, *v],
                    write: KvWrite::Append,
                }
            }
            ("KVAttention", [Some(q), Some(state), tail @ ..]) if tail.len() <= 1 => {
                KvOp::Attention {
                    state: read(*state)?,
                    query: *q,
                    mask: tail.first().copied().flatten(),
                    output,
                }
            }
            _ => return Err(malformed()),
        };
        ops.push(op);
    }
    for (id, value) in graph.values().iter() {
        if value
            .declared_type
            .as_ref()
            .and_then(TypeProto::opaque_type)
            .is_some()
            && !versions.contains(&id)
        {
            return Err(error(format!(
                "unresolved opaque value {id:?} ({:?}), supply a KVCache port or a KVAppend successor",
                value.name
            )));
        }
    }
    let mut plan = KvPlan::new(graph, ops)?;
    #[derive(Default)]
    struct InputFacts {
        dims: [Option<usize>; 4],
        query_heads_gcd: Option<NonZeroUsize>,
        reads_input: bool,
    }
    let lineage = plan.native_lineage();
    let mut geometry = HashMap::new();
    let dims = |id| {
        graph
            .value(id)
            .tensor_shape()
            .expect("validated rank-four operand")
    };
    for op in plan.source_operations() {
        let (state, constraints) = match op {
            KvOp::Import {
                state: KvSource::Native(id),
                ..
            } => {
                geometry.insert(id, InputFacts::default());
                continue;
            }
            KvOp::Update {
                past: KvSource::Native(past),
                step: [k, v],
                ..
            } => {
                let (k, v) = (dims(k), dims(v));
                (
                    past,
                    [
                        k[0].as_static().or(v[0].as_static()),
                        k[1].as_static().or(v[1].as_static()),
                        k[3].as_static(),
                        v[3].as_static(),
                    ],
                )
            }
            KvOp::Attention {
                state: KvSource::Native(id),
                query,
                output,
                ..
            } => {
                let root = lineage[&id].root;
                let facts = geometry.get_mut(&root).expect("validated input");
                facts.reads_input |= id == root;
                let (q, y) = (dims(query), dims(output));
                if let Some(heads) = q[1].as_static().or(y[1].as_static()) {
                    let heads = NonZeroUsize::new(heads).ok_or_else(|| {
                        error(format!(
                            "KVAttention {query:?} requires positive query heads"
                        ))
                    })?;
                    facts.query_heads_gcd =
                        requirements::combine_heads(facts.query_heads_gcd, Some(heads));
                }
                (
                    id,
                    [
                        q[0].as_static().or(y[0].as_static()),
                        None,
                        q[3].as_static(),
                        y[3].as_static(),
                    ],
                )
            }
            _ => unreachable!("native schema has no tensor state sources"),
        };
        let root = lineage[&state].root;
        let shape = &mut geometry.get_mut(&root).expect("validated input").dims;
        for (i, (known, dim)) in shape.iter_mut().zip(constraints).enumerate() {
            if matches!((*known,dim),(Some(a),Some(b)) if a!=b) || dim == Some(0) {
                return Err(error(format!(
                    "incompatible KVCache geometry for input {root:?} at version {state:?}: {} {known:?} vs {dim:?}",
                    ["batch", "heads", "key width", "value width"][i]
                )));
            }
            *known = known.or(dim);
        }
    }
    let mut requirements = Vec::with_capacity(geometry.len());
    for (input, facts) in geometry {
        let [batch, heads, key_width, value_width] = facts.dims;
        let facts = KvRequirements {
            batch,
            heads,
            key_width,
            value_width,
            reads_input: facts.reads_input,
            query_heads_gcd: facts.query_heads_gcd,
        }
        .resolve_heads()
        .map_err(|reason| error(format!("KVCache input {input:?}: {reason}")))?;
        requirements.push((input, facts));
    }
    requirements.sort_unstable_by_key(|(id, _)| id.0);
    plan.requirements = requirements.into_boxed_slice();
    Ok(plan)
}
