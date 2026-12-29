//! Native state admission. One topological walk resolves typed effects.
//! A caller bound supplies a limit, never a transition.
use super::*;
use std::{num::NonZeroUsize, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeKvInput {
    pub input: ValueId,
    pub capacity: NonZeroUsize,
}

mod requirements;
pub use requirements::{KvEmptyError, KvHistory, KvInputRows, KvRequirements};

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
    /// Tensor pairs have disjoint projections. Use the K port as a lookup
    /// key for the pair, never as evidence that two versions are equivalent.
    fn record_lineage(&self, versions: &mut HashMap<ValueId, NativeStateVersion>) {
        for op in self.source_operations() {
            let (state, root) = match op {
                KvOp::Import { state, .. } => (state, state.anchor()),
                KvOp::Update { past, next, .. } => {
                    for id in past.ports() {
                        versions
                            .get_mut(id)
                            .expect("validated source order")
                            .updated = true;
                    }
                    (next, versions[&past.anchor()].root)
                }
                KvOp::Attention { .. } | KvOp::Read { .. } => continue,
            };
            for &id in state.ports() {
                versions.insert(
                    id,
                    NativeStateVersion {
                        root,
                        updated: false,
                    },
                );
            }
        }
    }
}

/// Check an author's graph before a request or capacity policy exists.
/// Only the ONNX dimension range applies here. No executable plan escapes.
pub fn validate_native_schema(graph: &Graph) -> Result<(), String> {
    native_schema(graph).map(drop)
}

#[derive(Debug, Default, Clone)]
pub struct NativeSchema {
    pub(super) lineage: HashMap<ValueId, NativeStateVersion>,
    pub(super) specs: HashMap<ValueId, BundleSpec>,
    pub(super) appends: HashMap<ValueId, BundleAppend>,
}

impl NativeSchema {
    pub fn version(&self, id: ValueId) -> Option<NativeStateVersion> {
        self.lineage.get(&id).copied()
    }

    pub fn bundle_spec(&self, id: ValueId) -> Option<&BundleSpec> {
        let root = self.version(id)?.root;
        self.specs.get(&id).or_else(|| self.specs.get(&root))
    }

    /// A proved extent change on this particular output version.
    pub fn bundle_append(&self, id: ValueId) -> Option<BundleAppend> {
        self.appends.get(&id).copied()
    }

    /// Geometry for an explicitly requested empty history. A symbolic
    /// extent alone does not make a field a history. An actual append
    /// must establish its axis, with no other dimensions left to guess.
    pub fn empty_bundle_shape(&self, input: ValueId) -> Option<Vec<usize>> {
        let [field] = self.bundle_spec(input)?.fields.as_slice() else {
            return None;
        };
        let axis = self.appends.iter().find_map(|(&output, append)| {
            (self.version(output)?.root == input).then_some(append.axis)
        })?;
        // Every proved append needs a symbolic axis. With just one
        // symbol occurrence all sibling appends necessarily agree.
        field
            .shape
            .iter()
            .enumerate()
            .map(|(i, dim)| match dim {
                Dim::Static(n) => Some(*n),
                Dim::Symbolic(_) if i == axis => Some(0),
                Dim::Symbolic(_) => None,
            })
            .collect()
    }
}

/// Check an authored graph and return the version relationships for binding
/// validation without choosing a runtime capacity or lowering the graph.
pub fn native_schema(graph: &Graph) -> Result<NativeSchema, String> {
    let inputs = graph
        .inputs()
        .iter()
        .filter_map(|&input| {
            if bundle::is_bundle(graph, input) {
                return None;
            }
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
    Ok(inspect_native(graph, &inputs)?.schema)
}

/// A common SSA namespace with specialized access proofs. Neither proof
/// alone covers all state uses in a mixed graph.
#[derive(Debug, Clone)]
pub struct NativeStatePlan {
    schema: NativeSchema,
    bundles: Vec<BundleOp>,
    pub(super) kv: Option<Arc<KvPlan>>,
}

impl NativeStatePlan {
    pub(super) fn recognized(graph: &Graph, bindings: &[KvBinding]) -> Result<Self, String> {
        let (kv, schema) = recognize::with_schema(graph, bindings)?;
        Ok(Self {
            schema,
            bundles: Vec::new(),
            kv: Some(Arc::new(kv)),
        })
    }

    pub fn schema(&self) -> &NativeSchema {
        &self.schema
    }
    pub fn bundle_ops(&self) -> &[BundleOp] {
        &self.bundles
    }
    pub fn kv(&self) -> Option<&KvPlan> {
        self.kv.as_deref()
    }
    pub fn kv_guards(&self) -> Option<Arc<KvPlan>> {
        self.kv.clone()
    }
}

/// A KV-only consumer cannot silently discard other state dependencies.
pub fn inspect_kv(graph: &Graph, inputs: &[NativeKvInput]) -> Result<Arc<KvPlan>, String> {
    let plan = inspect_native(graph, inputs)?;
    if !plan.bundles.is_empty() {
        return Err(error(
            "TensorBundle operations require a complete NativeStateGraph",
        ));
    }
    plan.kv
        .ok_or_else(|| error("no KVCache input, declare the opaque graph boundary"))
}

/// Resolve all native operations against the original graph without lowering.
pub fn inspect_native(graph: &Graph, inputs: &[NativeKvInput]) -> Result<NativeStatePlan, String> {
    if graph.opset_import(DOMAIN) != Some(VERSION) || graph.ir_version.is_none_or(|v| v < 14) {
        return Err(format!(
            "expected {DOMAIN} opset {VERSION} and IR >= 14, got {:?} and {:?}. Rebuild the model with native opaque inputs and outputs.",
            graph.opset_import(DOMAIN),
            graph.ir_version
        ));
    }
    tensor_control::preflight(graph, 0)?;
    require_revisions(graph)?;
    tensor_control::check_scopes(graph)?;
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
    let mut schema = NativeSchema::default();
    let mut bundles = Vec::new();
    let mut field_reads = HashMap::new();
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
        if bundle::is_bundle(graph, id) {
            schema.lineage.insert(
                id,
                NativeStateVersion {
                    root: id,
                    updated: false,
                },
            );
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
    if versions.is_empty() && schema.lineage.is_empty() {
        return Err("declare at least one native opaque graph input".into());
    }
    for ports in [graph.inputs(), graph.outputs()] {
        let mut names = HashSet::new();
        for &id in ports {
            let name = graph.value(id).name.as_deref().unwrap_or_default();
            if name.is_empty() || !names.insert(name) {
                return Err(format!(
                    "give each public port a unique nonempty name, got {name:?} at {id:?}"
                ));
            }
        }
    }
    for id in graph
        .topological_order()
        .map_err(|e| error(format!("invalid state dependencies: {e:?}")))?
    {
        let n = graph.node(id);
        if n.domain() != DOMAIN {
            tensor_control::check_node(graph, id, n)?;
            if n.input_values().chain(n.output_values()).any(|v| {
                graph
                    .value(v)
                    .declared_type
                    .as_ref()
                    .and_then(TypeProto::opaque_type)
                    .is_some()
            }) {
                return Err(format!(
                    "{id:?} {} uses opaque state outside {DOMAIN}, use a typed state operation",
                    n.op_type
                ));
            }
            continue;
        }
        if matches!(n.op_type.as_str(), "StateRead" | "StateReplace") {
            let op = bundle::inspect_op(graph, id, &mut schema)?;
            // The caller must supply the entire checked tuple. An arbitrary
            // computed replacement has no such input geometry proof.
            if !bounds.is_empty()
                && let BundleOp::Read { state, outputs, .. } = &op
                && graph.value(*state).is_graph_input()
            {
                field_reads.extend(outputs.iter().enumerate().map(|(i, &id)| (id, (*state, i))));
            }
            bundles.push(op);
            continue;
        }
        let malformed = || {
            error(format!(
                "{id:?} invalid {DOMAIN}::{} at opset {VERSION}, use KVRead(state) with two distinct FP32 outputs or KVAppend(state,K,V) or KVAttention(Q,state,mask?,nonpad_kv_seqlen?) returning context and optional scores. Only KVAttention accepts visibility and score attributes",
                n.op_type
            ))
        };
        if !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.version.is_some_and(|version| version != VERSION as i64)
            || (n.op_type != "KVAttention" && !n.attributes.is_empty())
        {
            return Err(malformed());
        }
        let read = |value: ValueId| {
            if !versions.contains(&value) {
                return Err(error(format!(
                    "{id:?} {} requires an earlier KVCache definition for port {value:?}",
                    n.op_type
                )));
            }
            Ok(KvSource::Native(value))
        };
        if n.op_type == "KVRead" {
            let ([Some(state)], [Some(k), Some(v)]) = (n.inputs(), n.outputs()) else {
                return Err(malformed());
            };
            if k == v {
                return Err(malformed());
            }
            ops.push(KvOp::Read {
                state: read(*state)?,
                outputs: [*k, *v],
            });
            continue;
        }
        let (output, scores) = match n.outputs() {
            [Some(y)] => (*y, None),
            [Some(y), Some(scores)] if n.op_type == "KVAttention" && y != scores => {
                (*y, Some(*scores))
            }
            _ => return Err(malformed()),
        };
        let op = match (n.op_type.as_str(), n.inputs()) {
            ("KVAppend", [Some(parent), Some(k), Some(v)]) => {
                let past = read(*parent)?;
                let next = cache(graph, output)?;
                if !versions.insert(output) {
                    return Err(malformed());
                }
                KvOp::Update {
                    past,
                    next,
                    step: [*k, *v],
                    write: KvWrite::Append,
                }
            }
            ("KVAttention", [Some(q), Some(state), tail @ ..]) if tail.len() <= 2 => {
                let (options, mode) =
                    KvAttentionOptions::parse(n).map_err(|reason| format!("{id:?} {reason}"))?;
                if scores.is_none() && n.attributes.contains_key("qk_matmul_output_mode") {
                    return Err(error(format!(
                        "{id:?} qk_matmul_output_mode requires a second KVAttention output"
                    )));
                }
                KvOp::Attention {
                    state: read(*state)?,
                    query: *q,
                    mask: tail.first().copied().flatten(),
                    alignment: tail
                        .get(1)
                        .copied()
                        .flatten()
                        .map_or(KvAlignment::End, KvAlignment::External),
                    options,
                    scores: scores.map(|s| (s, mode)),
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
            && (schema.bundle_spec(id).is_none() || graph.is_initializer(id))
        {
            return Err(format!(
                "unresolved opaque value {id:?} ({:?}), supply a typed input or successor with a complete schema and no initializer",
                value.name
            ));
        }
    }
    let kv = if ops.is_empty() {
        None
    } else {
        let mut plan = KvPlan::new(graph, ops, &field_reads)?;
        resolve_geometry(graph, &mut plan, &mut schema)?;
        Some(Arc::new(plan))
    };
    Ok(NativeStatePlan {
        schema,
        bundles,
        kv,
    })
}

pub(super) fn resolve_geometry(
    graph: &Graph,
    plan: &mut KvPlan,
    schema: &mut NativeSchema,
) -> Result<(), String> {
    plan.record_lineage(&mut schema.lineage);
    let lineage = &schema.lineage;
    struct InputFacts {
        capacity: NonZeroUsize,
        dims: [Option<usize>; 4],
        query_heads_gcd: Option<NonZeroUsize>,
        rows: KvInputRows,
    }
    let mut geometry = HashMap::new();
    let dims = |id| {
        graph
            .value(id)
            .tensor_shape()
            .expect("validated rank-four operand")
    };
    let pair_dims = |k, v| {
        let (k, v) = (dims(k), dims(v));
        [
            k[0].as_static().or(v[0].as_static()),
            k[1].as_static().or(v[1].as_static()),
            k[3].as_static(),
            v[3].as_static(),
        ]
    };
    for op in plan.source_operations() {
        let (state, constraints) = match op {
            KvOp::Import { state, capacity } => {
                let mut facts = InputFacts {
                    capacity: NonZeroUsize::new(capacity)
                        .ok_or_else(|| error("KV capacity must be positive"))?,
                    dims: [None; 4],
                    rows: KvInputRows::Any,
                    query_heads_gcd: None,
                };
                if let KvSource::Tensors([k, v]) = state {
                    facts.dims = pair_dims(k, v);
                    if [k, v]
                        .iter()
                        .any(|&id| dims(id)[2].as_static().is_some_and(|n| n > 0))
                    {
                        facts.rows.require_nonempty();
                    }
                }
                geometry.insert(state.anchor(), facts);
                continue;
            }
            KvOp::Update {
                past,
                step: [k, v],
                write,
                ..
            } => {
                let past = past.anchor();
                if write.control().is_some() && past == lineage[&past].root {
                    let facts = geometry.get_mut(&past).expect("validated input");
                    facts.rows = KvInputRows::Full(facts.capacity);
                }
                (past, pair_dims(k, v))
            }
            KvOp::Read {
                state,
                outputs: [k, v],
            } => {
                let id = state.anchor();
                let root = lineage[&id].root;
                // Unlike attention, projecting an empty prefix is legal.
                if id == root
                    && [k, v]
                        .iter()
                        .any(|&port| dims(port)[2].as_static().is_some_and(|n| n > 0))
                {
                    geometry
                        .get_mut(&root)
                        .expect("validated input")
                        .rows
                        .require_nonempty();
                }
                (id, pair_dims(k, v))
            }
            KvOp::Attention {
                state,
                query,
                output,
                ..
            } => {
                let id = state.anchor();
                let root = lineage[&id].root;
                let facts = geometry.get_mut(&root).expect("validated input");
                if id == root {
                    facts.rows.require_nonempty();
                }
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
            rows: facts.rows,
            query_heads_gcd: facts.query_heads_gcd,
        }
        .resolve_heads()
        .map_err(|reason| error(format!("KVCache input {input:?}: {reason}")))?;
        requirements.push((input, facts));
    }
    requirements.sort_unstable_by_key(|(id, _)| id.0);
    plan.requirements = requirements.into_boxed_slice();
    Ok(())
}
