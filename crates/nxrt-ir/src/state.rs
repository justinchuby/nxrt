//! Experimental functional state domain. Only tensor ports cross the graph
//! boundary. Opaque values inside the graph are immutable SSA versions.
//! This module owns the schema and exact tensor decomposition, never storage.
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, TypeProto, ValueId, onnx::type_proto};
use std::collections::{HashMap, HashSet};
mod conv;
mod fixed_prefix;
mod plan;
mod positions;
mod projection;
mod recognize;
mod rows;
pub use conv::{ConvChainPlan, ConvChainRegion, ConvRegion, ConvSource};
pub use fixed_prefix::lower_fixed_attention_prefix;
pub use plan::{Binding, KvPlan};
pub use recognize::{KvFeedback, recognize_kv};
use recognize::{full_attention, paired_write};
pub use rows::{BoundKvRows, KvQueryRow, KvRowInputs, KvRowRegion};

pub const DOMAIN: &str = "pkg.nxrt.state";
pub const VERSION: u64 = 1;
pub type Pair = [ValueId; 2];

/// Physical addressing of one contiguous per-lane write into a full bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexedMode {
    Linear,
    Circular,
}

impl IndexedMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Circular => "circular",
        }
    }

    fn parse(attr: Option<&Attribute>) -> Option<Self> {
        match attr?.as_str()? {
            "linear" => Some(Self::Linear),
            "circular" => Some(Self::Circular),
            _ => None,
        }
    }
}

/// A successor either grows the history or preserves the physical extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvWrite {
    Append,
    Indexed {
        start: ValueId,
        mode: IndexedMode,
    },
    /// One distinct physical slot per row. Negative indices count from the end.
    Positions {
        positions: ValueId,
    },
}

impl KvWrite {
    fn control(self) -> Option<(ValueId, &'static str)> {
        match self {
            Self::Append => None,
            Self::Indexed { start, mode } => Some((start, mode.as_str())),
            Self::Positions { positions } => Some((positions, "positions")),
        }
    }
}

/// Author-provided provenance, or a proven match on an external tensor graph.
/// The two members of each pair are always key, then value.
#[derive(Clone, Copy, Debug)]
pub enum KvOp {
    Import {
        pair: Pair,
        capacity: usize,
    },
    Update {
        write: KvWrite,
        past: Pair,
        step: Pair,
        next: Pair,
    },
    Attention {
        state: Pair,
        query: ValueId,
        mask: Option<ValueId>,
        output: ValueId,
    },
}

fn error(reason: impl std::fmt::Display) -> String {
    format!(
        "{DOMAIN} v1: {reason}; provide a bounded FP32 KV graph with explicit tensor ports or use portable ONNX"
    )
}

fn opaque() -> TypeProto {
    TypeProto {
        value: Some(type_proto::Value::OpaqueType(type_proto::Opaque {
            domain: DOMAIN.into(),
            name: "KVCache".into(),
        })),
        ..Default::default()
    }
}

fn version(g: &mut Graph) -> ValueId {
    let id = g.create_value(DataType::Undefined, vec![]);
    g.value_mut(id).set_declared_type(Some(opaque()));
    id
}

fn wire(name: &str, inputs: Vec<Option<ValueId>>, outputs: Vec<ValueId>) -> Node {
    Node::new(NodeId(0), name, inputs, outputs).with_domain(DOMAIN)
}

fn require_scope(g: &Graph) -> Result<(), String> {
    if g.opset_import("") != Some(29)
        || g.opset_imports()
            .keys()
            .any(|d| !d.is_empty() && d != DOMAIN)
        || g.nodes()
            .values()
            .any(|n| !n.is_default_domain() && n.domain() != DOMAIN)
        || !g.subgraphs().is_empty()
        || !g.model_functions.is_empty()
        || g.conflicting_opset().is_some()
    {
        return Err(error(
            "expected a flat graph with default opset 29, no local functions and consistent node revisions",
        ));
    }
    g.validate()
        .map_err(|e| error(format!("invalid source graph {e:?}")))
}

fn standard_output(n: &Node, value: ValueId) -> bool {
    n.is_default_domain()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && n.outputs() == [Some(value)]
}

fn producer(g: &Graph, value: ValueId, op: &str) -> Result<NodeId, String> {
    let id = g
        .try_value(value)
        .and_then(|v| v.producer())
        .ok_or_else(|| error(format!("missing {op} producer for {value:?}")))?;
    let n = g.node(id);
    if n.op_type != op || !standard_output(n, value) {
        return Err(error(format!(
            "{id:?} must be a single-output standard {op}"
        )));
    }
    Ok(id)
}

/// Replace only the nodes recorded by the author. A stale record is an error.
/// Retain tensor exports so unconverted readers and public ports keep their IDs.
pub fn encode_kv(mut g: Graph, ops: &[KvOp]) -> Result<Graph, String> {
    require_scope(&g)?;
    if g.opset_import(DOMAIN).is_some()
        || g.nodes().values().any(|n| n.domain() == DOMAIN)
        || g.ir_version.is_some_and(|v| v < 14)
    {
        return Err(error(
            "expected a portable source with IR >= 14 and no state import",
        ));
    }
    // Check source IDs before creating any new arena entries.
    for op in ops {
        if let KvOp::Import { pair, .. } = op
            && pair
                .iter()
                .any(|&id| !g.try_value(id).is_some_and(|v| v.is_graph_input()))
        {
            return Err(error(format!("invalid KV input pair {pair:?}")));
        }
    }
    g.ir_version.get_or_insert(14);
    g.set_opset_import(DOMAIN, VERSION);
    let mut versions = HashMap::new();
    for op in ops {
        let get = |pair: Pair| {
            versions
                .get(&pair)
                .copied()
                .ok_or_else(|| error(format!("unbound KV version {pair:?}")))
        };
        match *op {
            KvOp::Import { pair, capacity } => {
                let s = version(&mut g);
                if versions.insert(pair, s).is_some() {
                    return Err(error(format!("duplicate import for {pair:?}")));
                }
                let mut n = wire("KVImport", pair.map(Some).to_vec(), vec![s]);
                n.attributes.insert(
                    "capacity".into(),
                    Attribute::Int(
                        i64::try_from(capacity).map_err(|_| error("capacity exceeds INT64"))?,
                    ),
                );
                g.insert_node(n);
            }
            KvOp::Update {
                write,
                past,
                step,
                next,
            } => {
                let parent = get(past)?;
                let (nodes, base, rows, kind) = paired_write(&g, next).ok_or_else(|| {
                    error(format!(
                        "expected paired Concat, TensorScatter or whole-row ScatterElements producers for {next:?}"
                    ))
                })?;
                if (base, rows, kind) != (past, step, write) {
                    return Err(error(format!(
                        "{nodes:?} do not match the declared past, step and write {write:?}"
                    )));
                }
                let s = version(&mut g);
                let mut inputs = vec![Some(parent), Some(step[0]), Some(step[1])];
                let grids = matches!(write, KvWrite::Positions { .. })
                    .then(|| nodes.map(|id| g.node(id).inputs()[1]));
                let node = if let Some((control, mode)) = write.control() {
                    inputs.push(Some(control));
                    let mut n = wire("KVUpdate", inputs, vec![s]);
                    n.attributes
                        .insert("mode".into(), Attribute::String(mode.into()));
                    n
                } else {
                    wire("KVAppend", inputs, vec![s])
                };
                g.replace_node(nodes[0], node);
                g.replace_node(nodes[1], wire("KVExport", vec![Some(s)], next.to_vec()));
                if let Some([Some(k), Some(v)]) = grids {
                    positions::retire_grids(&mut g, [k, v]);
                }
                versions.insert(next, s);
            }
            KvOp::Attention {
                state,
                query,
                mask,
                output,
            } => {
                let s = get(state)?;
                let id = producer(&g, output, "Attention")?;
                let n = g.node(id);
                let mut operands = vec![Some(query), Some(state[0]), Some(state[1])];
                if mask.is_some() || n.inputs().len() == 4 {
                    operands.push(mask);
                }
                if n.inputs() != operands || !full_attention(n) {
                    return Err(error(format!(
                        "{id:?} requires full noncausal Attention and an optional visibility mask"
                    )));
                }
                let mut args = vec![Some(query), Some(s)];
                if mask.is_some() {
                    args.push(mask);
                }
                g.replace_node(id, wire("KVAttention", args, vec![output]));
            }
        }
    }
    decode(&g)?;
    Ok(g)
}

#[derive(Debug)]
enum Action {
    Import(NodeId, ValueId),
    Update(NodeId, NodeId, ValueId),
    Read(NodeId),
}

/// Decode in dependency order. Each successor has one lossless tensor projection
/// in this profile, including successors used by more than one reader.
fn decode(g: &Graph) -> Result<(KvPlan, Vec<Action>), String> {
    if g.opset_import(DOMAIN) != Some(VERSION) || g.ir_version.is_none_or(|v| v < 14) {
        return Err(error(format!(
            "expected {DOMAIN} opset 1 and IR >= 14, got {:?} and {:?}",
            g.opset_import(DOMAIN),
            g.ir_version
        )));
    }
    require_scope(g)?;
    let mut exports = HashMap::new();
    for (id, n) in g.nodes().iter().filter(|(_, n)| n.domain() == DOMAIN) {
        if !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.version.is_some_and(|v| v != 1)
            || n.attributes.len()
                != usize::from(matches!(n.op_type.as_str(), "KVImport" | "KVUpdate"))
        {
            return Err(error(format!(
                "{id:?} {} has an unsupported overload, revision, artifact or attributes",
                n.op_type
            )));
        }
        if n.op_type == "KVExport" {
            let ([Some(s)], [Some(k), Some(v)]) = (n.inputs(), n.outputs()) else {
                return Err(error(format!(
                    "{id:?} KVExport needs one state and two tensor outputs"
                )));
            };
            if k == v || exports.insert(*s, (id, [*k, *v])).is_some() {
                return Err(error(format!(
                    "{id:?} duplicate KVExport or aliased outputs"
                )));
            }
        }
    }
    let mut versions = HashMap::new();
    let mut ops = Vec::new();
    let mut actions = Vec::new();
    for id in g.topological_order().map_err(error)? {
        let n = g.node(id);
        if n.domain() != DOMAIN {
            continue;
        }
        let resolve = |s: &ValueId| {
            versions.get(s).copied().ok_or_else(|| {
                error(format!(
                    "{id:?} {} input {s:?} has no KV producer",
                    n.op_type
                ))
            })
        };
        match (n.op_type.as_str(), n.inputs(), n.outputs()) {
            ("KVImport", [Some(k), Some(v)], [Some(s)]) => {
                let capacity = n
                    .attr("capacity")
                    .and_then(Attribute::as_int)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| {
                        error(format!(
                            "{id:?} KVImport requires a positive INT64 capacity"
                        ))
                    })?;
                versions.insert(*s, [*k, *v]);
                ops.push(KvOp::Import {
                    pair: [*k, *v],
                    capacity,
                });
                actions.push(Action::Import(id, *s));
            }
            (
                op @ ("KVAppend" | "KVUpdate"),
                [Some(s), Some(k), Some(v), tail @ ..],
                [Some(next)],
            ) => {
                let write = match (op, tail) {
                    ("KVAppend", []) => KvWrite::Append,
                    ("KVUpdate", [Some(positions)]) if n.attr("mode").and_then(Attribute::as_str) == Some("positions") =>
                        KvWrite::Positions { positions: *positions },
                    ("KVUpdate", [Some(start)]) => KvWrite::Indexed {
                        start: *start,
                        mode: IndexedMode::parse(n.attr("mode")).ok_or_else(|| {
                            error(format!("{id:?} KVUpdate requires mode linear or circular for starts, or positions for rows"))
                        })?,
                    },
                    _ => {
                        return Err(error(format!(
                            "{id:?} {op} requires state, K, V and only KVUpdate takes a write index input"
                        )));
                    }
                };
                let past = resolve(s)?;
                let (export, pair) = exports.remove(next).ok_or_else(|| {
                    error(format!("{id:?} {op} needs exactly one KVExport projection"))
                })?;
                versions.insert(*next, pair);
                ops.push(KvOp::Update {
                    write,
                    past,
                    step: [*k, *v],
                    next: pair,
                });
                actions.push(Action::Update(id, export, *next));
            }
            ("KVAttention", [Some(q), Some(s), rest @ ..], [Some(output)]) if rest.len() <= 1 => {
                ops.push(KvOp::Attention {
                    state: resolve(s)?,
                    query: *q,
                    mask: rest.first().copied().flatten(),
                    output: *output,
                });
                actions.push(Action::Read(id));
            }
            ("KVExport", _, _) => (),
            _ => {
                return Err(error(format!(
                    "{id:?} unknown operator or malformed slots for {}",
                    n.op_type
                )));
            }
        }
    }
    if !exports.is_empty() || versions.is_empty() {
        return Err(error("missing KV versions or unmatched export"));
    }
    for (id, v) in g.values().iter() {
        let is_state = versions.contains_key(&id);
        let declared = matches!(
            v.declared_type.as_ref().and_then(|t|t.value.as_ref()),
            Some(type_proto::Value::OpaqueType(t)) if t.domain==DOMAIN
        );
        if is_state != declared
            || (is_state
                && (v.declared_type.as_ref() != Some(&opaque())
                    || v.is_graph_input()
                    || v.is_graph_output()
                    || g.is_initializer(id)
                    || !g.has_uses(id)
                    || g.consumers(id)
                        .iter()
                        .any(|&n| g.node(n).domain() != DOMAIN)))
        {
            return Err(error(format!(
                "{id:?} must be a live internal Opaque({DOMAIN}, KVCache) with only typed consumers"
            )));
        }
    }
    Ok((KvPlan::new(g, ops)?, actions))
}

/// Validate the experimental region without rewriting the source. Providers
/// can decline a valid profile and leave the original graph available.
pub fn inspect_kv(graph: &Graph) -> Result<KvPlan, String> {
    decode(graph).map(|(plan, _)| plan)
}

/// Consume an experimental graph and recover a standard tensor graph with
/// exactly the same public ABI. Retain the returned plan for invocation guards.
pub fn expand_kv(mut g: Graph) -> Result<(Graph, KvPlan), String> {
    let (plan, actions) = decode(&g)?;
    let mut dead = Vec::new();
    for (&op, action) in plan.ops.iter().zip(actions) {
        match (op, action) {
            (KvOp::Import { .. }, Action::Import(id, s)) => {
                g.remove_node(id);
                dead.push(s);
            }
            (
                KvOp::Update {
                    write,
                    past,
                    step,
                    next,
                },
                Action::Update(id, export, s),
            ) => {
                let build = |i: usize, op: &str, inputs| {
                    let mut n = Node::new(NodeId(0), op, inputs, vec![next[i]]);
                    n.attributes.insert("axis".into(), Attribute::Int(2));
                    n
                };
                let lanes = [0, 1];
                let [k, v] = match write {
                    KvWrite::Append => {
                        lanes.map(|i| build(i, "Concat", vec![Some(past[i]), Some(step[i])]))
                    }
                    KvWrite::Positions { positions } => {
                        let grids = positions::expand_grids(&mut g, positions, step);
                        lanes.map(|i| {
                            build(
                                i,
                                "ScatterElements",
                                vec![Some(past[i]), Some(grids[i]), Some(step[i])],
                            )
                        })
                    }
                    KvWrite::Indexed { start, mode } => lanes.map(|i| {
                        let mut n = build(
                            i,
                            "TensorScatter",
                            vec![Some(past[i]), Some(step[i]), Some(start)],
                        );
                        n.attributes
                            .insert("mode".into(), Attribute::String(mode.as_str().into()));
                        n
                    }),
                };
                g.replace_node(export, v);
                g.replace_node(id, k);
                dead.push(s);
            }
            (
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output,
                },
                Action::Read(id),
            ) => {
                let mut n = Node::new(
                    NodeId(0),
                    "Attention",
                    vec![Some(query), Some(state[0]), Some(state[1]), mask],
                    vec![output],
                );
                n.attributes.insert("is_causal".into(), Attribute::Int(0));
                g.replace_node(id, n);
            }
            _ => unreachable!("decode emits paired operations and rewrites"),
        }
    }
    for id in dead {
        g.gc_value_if_orphan(id);
    }
    g.remove_opset_import(DOMAIN);
    g.validate()
        .map_err(|e| error(format!("expanded graph failed validation: {e:?}")))?;
    Ok((g, plan))
}
