//! Functional state operations. A native state edge names one immutable
//! version. Standard tensor patterns can prove the same version dependencies.
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, TypeProto, ValueId, onnx::type_proto};
use std::collections::{HashMap, HashSet};
mod bundle;
mod tensor_control;
pub use bundle::{BundleAppend, BundleField, BundleOp, BundleSpec, bundle_type};
pub use tensor_control::{
    tensor_scan_outputs, validate_tensor_if_branches, validate_tensor_loop_body,
};
mod conv;
mod effects;
mod extent;
mod feedback;
pub use feedback::FixedBundleFeedback;
mod visibility;
pub use visibility::{KvAttentionOptions, KvScoreMode, KvVisibility};
mod fixed_prefix;
mod lower;
pub use lower::{KvTensorGraph, NativeStateGraph, StateTensorGraph, lower_kv};
mod native;
pub use native::{
    KvEmptyError, KvHistory, KvInputRows, KvRequirements, NativeKvInput, NativeSchema,
    NativeStatePlan, NativeStateVersion, inspect_kv, inspect_native, native_schema,
    uses_state_domain, validate_native_schema,
};
mod paired;
mod plan;
mod projection;
mod recognize;
pub use paired::{KvReplacement, KvReplacements, RecognizedKvGraph};
mod rows;
pub use conv::{ConvChainPlan, ConvChainRegion, ConvRegion, ConvSource};
use effects::KvEffects;
pub use effects::StateValueId;
pub use fixed_prefix::lower_fixed_attention_prefix;
pub use plan::{Binding, BoundKvTransitions, KvPlan, KvPrefixInputs, KvRowCounts, KvRowFeed};
pub use recognize::{KvBinding, recognize_kv};

pub use rows::{
    BoundKvRows, KvIndexRule, KvMaskKeys, KvPositionRule, KvQueryRow, KvRangeMask, KvReaderOptions,
    KvRowField, KvRowInputs, KvRowMask, KvRowOperand, KvRowPartition, KvRowRegion, KvRowWave,
    KvRowWiring, KvScore, KvScoreKind, KvScoreRows, KvTensorStage,
};

/// Align a score operand to [batch, head, query, key]. A scalar stores
/// one value for the whole grid. Keep the authored rank separately since
/// a vector with one key does not authorize implicit key broadcasting.
pub fn kv_mask_axes<T: Clone>(shape: &[T], one: T) -> Option<[T; 4]> {
    if shape.len() > 4 {
        return None;
    }
    let mut axes = std::array::from_fn(|_| one.clone());
    axes[4 - shape.len()..].clone_from_slice(shape);
    Some(axes)
}

pub const DOMAIN: &str = "pkg.nxrt.state";
pub const VERSION: u64 = 2;
pub type Pair = [ValueId; 2];

/// Source identity for one immutable definition, before dense plan numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvSource {
    Tensors(Pair),
    Native(ValueId),
}

impl KvSource {
    /// A graph-local lookup key for a disjoint set of state ports. Both
    /// projections still identify the tensor version in the effect plan.
    pub fn anchor(self) -> ValueId {
        self.ports()[0]
    }

    fn ports(&self) -> &[ValueId] {
        match self {
            Self::Tensors(pair) => pair,
            Self::Native(id) => std::slice::from_ref(id),
        }
    }
}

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

    // Only TensorScatter defaults to the penultimate axis and linear mode.
    // Both recognition and bounded reads require rank-four BNSH banks.
    fn tensor_scatter(n: &Node) -> Option<Self> {
        if !matches!(n.attr("axis"), None | Some(Attribute::Int(2 | -2)))
            || !n
                .attributes
                .keys()
                .all(|k| matches!(k.as_str(), "mode" | "axis"))
        {
            return None;
        }
        let Some(mode) = n.attr("mode") else {
            return Some(Self::Linear);
        };
        match mode.as_str()? {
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
    /// Distinct physical slots per lane, supplied by a single Int64 [B,T] map.
    Positions {
        positions: ValueId,
    },
}

impl KvWrite {
    fn control(self) -> Option<ValueId> {
        match self {
            Self::Append => None,
            Self::Indexed { start, .. } => Some(start),
            Self::Positions { positions } => Some(positions),
        }
    }
}

/// Query positions for one Attention reader. Only an external frontier
/// can shorten the valid prefix. No rule changes the stored history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvAlignment {
    /// Last query at the last key of the observed version (native KVAttention).
    End,
    /// Last query at the end of a caller-supplied nonpad_kv_seqlen.
    External(ValueId),
    /// First query at key zero (standard Attention without a cache).
    Start,
    /// First query at the first appended key (standard Attention with past).
    AfterPast,
}

impl KvAlignment {
    fn lengths(self) -> Option<ValueId> {
        match self {
            Self::External(id) => Some(id),
            _ => None,
        }
    }

    pub fn end_aligned(self) -> bool {
        matches!(self, Self::End | Self::External(_))
    }
}

/// KV edges use the source representation during proof and plan-local
/// StateValueId after resolution. Ordinary operands always reference the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KvOp<S> {
    Import {
        state: S,
        capacity: usize,
    },
    Update {
        write: KvWrite,
        past: S,
        step: Pair,
        next: S,
    },
    /// Read logical K and V in append order without advancing a version.
    Read {
        state: S,
        outputs: Pair,
    },
    Attention {
        state: S,
        query: ValueId,
        mask: Option<ValueId>,
        alignment: KvAlignment,
        options: KvAttentionOptions,
        scores: Option<(ValueId, KvScoreMode)>,
        output: ValueId,
    },
}

fn error(reason: impl std::fmt::Display) -> String {
    format!("KV profile: {reason}. Supply compatible FP32 operands and a bounded history")
}

/// Nominal graph type. Shape and capacity are checked separately.
pub fn kv_cache_type() -> TypeProto {
    opaque_type("KVCache")
}

fn opaque_type(name: &str) -> TypeProto {
    TypeProto {
        value: Some(type_proto::Value::OpaqueType(type_proto::Opaque {
            domain: DOMAIN.into(),
            name: name.into(),
        })),
        ..Default::default()
    }
}

fn require_scope(g: &Graph) -> Result<(), String> {
    if !g.subgraphs().is_empty() {
        return Err("tensor recognition requires a flat graph".into());
    }
    // Structural tensor recognition assumes only standard tensor operators.
    if g.opset_import(crate::ml_maps::DOMAIN).is_some() {
        return Err("tensor recognition requires the default tensor domain".into());
    }
    require_revisions(g)
}

fn require_revisions(g: &Graph) -> Result<(), String> {
    if g.opset_import("") != Some(29)
        || !g.model_functions.is_empty()
        || g.conflicting_opset().is_some()
    {
        return Err("expected a graph with default opset 29, no local functions and consistent node revisions".into());
    }
    // Native graphs may compose standard ONNX-ML operations with the
    // tensor projection. Their operators cannot consume opaque values.
    for (domain, &version) in g.opset_imports() {
        match domain.as_str() {
            "" | DOMAIN => {}
            crate::ml_maps::DOMAIN if (1..=5).contains(&version) => {}
            _ => {
                return Err(format!(
                    "unsupported import {domain:?} opset {version}, use standard opset 29, ai.onnx.ml 1 through 5 and {DOMAIN} opset {VERSION}"
                ));
            }
        }
    }
    for (id, n) in g.nodes().iter() {
        if g.opset_import(n.domain()).is_none() {
            return Err(format!(
                "node {id:?} {} requires an opset import for {:?}",
                n.op_type,
                n.domain()
            ));
        }
    }
    g.validate()
        .map_err(|e| format!("invalid source graph {e:?}"))
}

// Only standard ONNX axes are relative to rank. A state declaration
// such as append_axis is already a canonical, nonnegative index.
fn concat_axis(node: &Node, rank: usize) -> Option<usize> {
    if node.attributes.len() != 1 {
        return None;
    }
    crate::try_resolve_axis(node.attr("axis")?.as_int()?, rank)
}

fn standard_output(n: &Node, value: ValueId) -> bool {
    n.is_default_domain()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && n.outputs() == [Some(value)]
}

fn derived_producer(g: &Graph, id: ValueId, op: &str, dtype: DataType) -> Option<NodeId> {
    let v = g.value(id);
    if v.is_graph_input() || g.is_initializer(id) || v.tensor_dtype() != Some(dtype) {
        return None;
    }
    producer(g, id, op).ok()
}

/// Trace the original output axes, never their extents. Exporters can
/// insert singleton axes together or one at a time. Each node numbers
/// axes in its own output rank, before we remove any of its insertions.
fn unsqueezed(
    g: &Graph,
    mut id: ValueId,
    dtype: DataType,
    rank: usize,
    inserted: &[usize],
) -> Option<ValueId> {
    let input_rank = rank.checked_sub(inserted.len())?;
    let mut axes = (0..rank).collect::<Vec<_>>();
    while axes.len() > input_rank {
        // ONNX need not annotate intermediate views. The root below
        // proves the element type, and every Unsqueeze preserves it.
        let view = g.value(id);
        if view.is_graph_input()
            || g.is_initializer(id)
            || view.rank().is_some_and(|r| r != axes.len())
            || match view.tensor_dtype() {
                Some(actual) => actual != dtype,
                None => view.declared_type.is_some(),
            }
        {
            return None;
        }
        let node = g.node(producer(g, id, "Unsqueeze").ok()?);
        let [Some(source), Some(control)] = node.inputs() else {
            return None;
        };
        let crate::WeightRef::Inline(t) = immutable(g, *control)? else {
            return None;
        };
        let [count] = t.dims[..] else { return None };
        if !node.attributes.is_empty()
            || t.dtype != DataType::Int64
            || count == 0
            || count > axes.len() - input_rank
            || t.data.len() != count * 8
        {
            return None;
        }
        let values = crate::read_vec_le::<i64>(&t.data).ok()?;
        let mut indices = crate::squeeze::normalize_axes(&values, axes.len()).ok()?;
        indices.sort_unstable();
        for index in indices.into_iter().rev() {
            if !inserted.contains(&axes.remove(index)) {
                return None;
            }
        }
        id = *source;
    }
    let source = g.value(id);
    (source.tensor_dtype() == Some(dtype) && source.rank().is_none_or(|r| r == input_rank))
        .then_some(id)
}

fn immutable(g: &Graph, id: ValueId) -> Option<&crate::WeightRef> {
    let v = g.value(id);
    if v.is_graph_input() || v.producer().is_some() {
        return None;
    }
    g.initializers().get(&id)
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
