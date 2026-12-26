//! Schema validation for the first native FP32 KV profile. A domain import
//! selects semantics. A caller bound supplies a limit, never a transition.
use super::*;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeKvInput {
    pub input: ValueId,
    pub capacity: NonZeroUsize,
}

/// Logical facts common to all descendants of one graph input. A graph
/// that reads its input directly requires nonempty history at invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRequirements {
    pub batch: Option<usize>,
    pub heads: Option<usize>,
    pub key_width: Option<usize>,
    pub value_width: Option<usize>,
    pub reads_input: bool,
}

impl KvRequirements {
    /// An empty history can be requested without further facts only when
    /// the graph proves every extent and no reader observes the empty input.
    pub fn empty_history(self) -> Option<KvHistory> {
        let history = KvHistory {
            batch: self.batch?,
            heads: self.heads?,
            length: 0,
            key_width: self.key_width?,
            value_width: self.value_width?,
        };
        self.accepts(history).then_some(history)
    }

    pub fn accepts(self, history: KvHistory) -> bool {
        let observed = [
            history.batch,
            history.heads,
            history.key_width,
            history.value_width,
        ];
        (!self.reads_input || history.length > 0)
            && self
                .dimensions()
                .into_iter()
                .zip(observed)
                .all(|(expected, actual)| actual > 0 && expected.is_none_or(|n| n == actual))
    }
    pub(super) fn dimensions(self) -> [Option<usize>; 4] {
        [self.batch, self.heads, self.key_width, self.value_width]
    }
}

/// Concrete geometry supplied by the owner of an immutable state version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvHistory {
    pub batch: usize,
    pub heads: usize,
    pub length: usize,
    pub key_width: usize,
    pub value_width: usize,
}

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
pub fn validate_kv_schema(graph: &Graph) -> Result<(), String> {
    inspect_kv_schema(graph).map(drop)
}

/// Check an authored graph and return the version relationships for binding
/// validation without choosing a runtime capacity or lowering the graph.
pub fn kv_schema_lineage(graph: &Graph) -> Result<HashMap<ValueId, NativeStateVersion>, String> {
    Ok(inspect_kv_schema(graph)?.native_lineage())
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
    let mut roots = HashMap::new();
    let mut geometry = HashMap::new();
    let mut reads = HashSet::new();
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
                roots.insert(id, id);
                geometry.insert(id, [None; 4]);
                continue;
            }
            KvOp::Update {
                past: KvSource::Native(past),
                next: KvSource::Native(next),
                step: [k, v],
                ..
            } => {
                roots.insert(next, roots[&past]);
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
                reads.insert(id);
                let (q, y) = (dims(query), dims(output));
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
        let root = roots[&state];
        let shape = geometry.get_mut(&root).unwrap();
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
    for op in plan.source_operations() {
        if let KvOp::Attention {
            state: KvSource::Native(id),
            query,
            ..
        } = op
            && let (Some(hq), Some(hk)) = (dims(query)[1].as_static(), geometry[&roots[&id]][1])
            && hq % hk != 0
        {
            return Err(error(format!(
                "KVAttention {query:?} requires query heads {hq} divisible by KV heads {hk}"
            )));
        }
    }
    let mut requirements = geometry
        .into_iter()
        .map(|(input, [batch, heads, key_width, value_width])| {
            (
                input,
                KvRequirements {
                    batch,
                    heads,
                    key_width,
                    value_width,
                    reads_input: reads.contains(&input),
                },
            )
        })
        .collect::<Vec<_>>();
    requirements.sort_unstable_by_key(|(id, _)| id.0);
    plan.requirements = requirements.into_boxed_slice();
    Ok(plan)
}
