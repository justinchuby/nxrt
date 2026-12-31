//! Read logical K/V through a common Gather table. Only the private
//! page projections and proven mask expressions disappear. The table stays live on every call.
use super::*;
use nxrt_ir::{
    Graph, NodeId, ValueId, WeightRef, as_static_shape,
    graph_rewrite::{self, OptimizationPass, PassContext},
    state::KvScoreMode,
};

pub(crate) struct Fuse {
    pub(crate) subgroup: bool,
}
pub(crate) const OP: &str = "IndexedAttention";

pub(crate) struct Plan {
    inputs: Vec<Vec<usize>>,
    output: Vec<usize>,
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    pages: Pages,
    external_cache: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Pages {
    pub count: i32,
    pub size: i32,
    pub columns: i32,
    pub mask_storage: MaskStorage,
    pub log_normalizer: bool,
    // Signed [B,H,Q,1 or 2] exclusive ends or half-open intervals.
    pub bounds: Option<[i32; 4]>,
}

/// Physical mask operand of an indexed call, when present.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MaskStorage {
    Bias,
    Packed,
}

impl MaskStorage {
    pub(super) fn dtype(self) -> DataType {
        match self {
            Self::Bias => DataType::Float32,
            Self::Packed => DataType::Bool,
        }
    }
}

impl Plan {
    // A private call carries logical Attention attributes and port roles.
    // Derive every allocation extent from this graph, never from serialized
    // shader geometry or a pointer into the original compilation.
    #[cfg(test)]
    fn resolve(g: &Graph, n: &Node) -> Option<Self> {
        Self::decode(g, n, true)
    }

    pub(crate) fn decode(g: &Graph, n: &Node, subgroup: bool) -> Option<Self> {
        if !crate::drift::rewrite::dense_call(g, n, OP) {
            return None;
        }
        let mut attn = n.clone();
        let version = u64::try_from(attn.attributes.remove("attention_opset")?.as_int()?).ok()?;
        if !(23..=29).contains(&version) {
            return None;
        }
        let mut flag = |name: &str| match attn.attributes.remove(name)?.as_int()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        let masked = flag("has_mask")?;
        let bounded = flag("has_bounds")?;
        let external_cache = flag("has_lengths")?;
        let repeat = flag("repeat_key")?;
        let [Some(q), Some(k), Some(v), tail @ .., Some(table)] = n.inputs() else {
            return None;
        };
        if tail.len() != usize::from(masked) + usize::from(bounded) + usize::from(external_cache)
            || tail.iter().any(Option::is_none)
        {
            return None;
        }
        let mut tail = tail.iter().copied().flatten();
        let mask_id = masked.then(|| tail.next()).flatten();
        let bound_id = bounded.then(|| tail.next()).flatten();
        let lengths = tail.next();
        let [Some(y), rest @ ..] = n.outputs() else {
            return None;
        };
        let log_normalizer = match rest {
            [] => false,
            [Some(z)] if z != y => true,
            _ => return None,
        };
        attn.op_type = "Attention".into();
        attn.set_domain("");
        attn.version = None;
        attn.set_inputs(vec![
            Some(*q),
            Some(*k),
            Some(*v),
            mask_id,
            None,
            None,
            lengths,
        ]);
        attn.set_outputs(vec![Some(*y)]);
        let spec = AttentionSpec::parse(&attn, version)?;
        let query = shape(g, *q, DataType::Float32)?;
        let &[batch, heads, rows, _] = query.as_slice() else {
            return None;
        };
        if spec.data_rank()? != 4 || (rows != 1 && !external_cache && !log_normalizer) {
            return None;
        }
        let key = shape(g, *k, DataType::Float32)?;
        let value = shape(g, *v, DataType::Float32)?;
        let &[count, size, kv_heads, depth] = key.as_slice() else {
            return None;
        };
        if value.len() != 4 || value[..3] != key[..3] {
            return None;
        }
        let table = shape(g, *table, DataType::Int32)?;
        let &[b, columns] = table.as_slice() else {
            return None;
        };
        if b != batch {
            return None;
        }
        let time = columns.checked_mul(size)?;
        let mut inputs = vec![
            query,
            vec![batch, kv_heads, time, depth],
            vec![batch, kv_heads, time, value[3]],
        ];
        checked_dims(&inputs[1])?;
        checked_dims(&inputs[2])?;
        let mut mask_storage = MaskStorage::Bias;
        if let Some(id) = mask_id {
            if g.try_value(id)?.dtype() == DataType::Bool {
                mask_storage = MaskStorage::Packed;
            }
            let dims = shape(g, id, mask_storage.dtype())?;
            if bounded
                && (mask_storage != MaskStorage::Packed
                    || dims.len() != 4
                    || dims[2] != 1
                    || dims[3] != time)
            {
                return None;
            }
            inputs.push(dims);
        }
        if repeat && (!masked || bounded || inputs[3].last() != Some(&1)) {
            return None;
        }
        if let Some(id) = lengths {
            inputs.resize(6, Vec::new());
            inputs.push(shape(g, id, DataType::Int64)?);
        }
        let attention = if !log_normalizer && let Some(a) = spec.geometry(&inputs) {
            a
        } else {
            let a = spec.geometry_with_options(&inputs, false)?;
            (subgroup && lowering::stream::eligible(a.geometry, log_normalizer)).then_some(a)?
        };
        let output = shape(g, *y, DataType::Float32)?;
        if attention.outputs[0] != output {
            return None;
        }
        if let [Some(z)] = rest
            && shape(g, *z, DataType::Float32)? != [batch, heads, rows, 1]
        {
            return None;
        }
        let (mut geometry, mask) = (attention.geometry, attention.mask);
        if repeat {
            geometry[11] = 1;
        }
        if external_cache {
            inputs.drain(3 + usize::from(masked)..6);
        }
        let bounds = if let Some(id) = bound_id {
            let dims = shape(g, id, DataType::Int32)?;
            if dims.len() != 4
                || !matches!(dims[3], 1 | 2)
                || nxrt_ir::broadcast_shapes(&dims[..3], &[batch, heads, rows]).ok()?
                    != [batch, heads, rows]
            {
                return None;
            }
            let checked = checked_dims(&dims)?.try_into().ok()?;
            inputs.insert(3 + usize::from(masked), dims);
            Some(checked)
        } else {
            None
        };
        inputs[1] = key;
        inputs[2] = value;
        inputs.push(table);
        let pages = Pages {
            count: count as i32,
            size: size as i32,
            columns: columns as i32,
            mask_storage,
            log_normalizer,
            bounds,
        };
        Some(Self {
            inputs,
            output,
            geometry,
            mask,
            pages,
            external_cache,
        })
    }

    pub(crate) fn prepare(&self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let handle = lowering::compile_with_pages(
            &backend.builder_api,
            self.geometry,
            self.mask,
            Some(self.pages),
        )?;
        let mut outputs = vec![self.output.clone()];
        if self.pages.log_normalizer {
            let [b, h, _, u, ..] = self.geometry;
            outputs.push(vec![b as usize, h as usize, u as usize, 1]);
        }
        Ok(Box::new(AttentionKernel {
            graph: DeviceGraph { handle, backend },
            inputs: self.inputs.clone(),
            outputs,
            mask: self.mask.is_some(),
            has_past: false,
            past: 0,
            external_cache: self.external_cache,
            cache_length: self.geometry[4],
            pages: Some(self.pages),
        }))
    }
}

fn shape(g: &Graph, id: ValueId, dtype: DataType) -> Option<Vec<usize>> {
    let v = g.value(id);
    if v.tensor_dtype()? != dtype {
        return None;
    }
    // Unknown rank also has an empty raw shape. Only a known rank of
    // zero authorizes one scalar read across every row and key.
    let dims = as_static_shape(v.tensor_shape()?)?;
    checked_dims(&dims)?;
    Some(dims)
}

struct Read {
    nodes: Vec<NodeId>,
    pool: ValueId,
    table: ValueId,
    physical: Vec<usize>,
    logical: Vec<usize>,
}

fn read(g: &Graph, output: ValueId) -> Option<Read> {
    let private = |id| {
        let n = g.node(g.value(id).producer()?);
        (n.is_default_domain()
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
            && n.outputs() == [Some(id)]
            && (id == output || g.uses(id).len() == 1)
            && !g.outputs().contains(&id))
        .then_some(n)
    };
    // Token-major pages become [batch, time, head, width] after
    // flattening blocks and rows. Even when time == heads the axis
    // permutation is part of the proof, not inferable from extents.
    let last = private(output)?;
    let (reshape, transpose) = if last.op_type == "Transpose" {
        let &[Some(x)] = last.inputs() else {
            return None;
        };
        if g.effective_opset(last)? == 0
            || last.attributes.len() != 1
            || last.attr("perm")?.as_ints()? != [0, 2, 1, 3]
        {
            return None;
        }
        (private(x)?, Some(last.id()))
    } else {
        (last, None)
    };
    let &[Some(rows), Some(dims)] = reshape.inputs() else {
        return None;
    };
    if reshape.op_type != "Reshape"
        || g.effective_opset(reshape)? < 5
        || !reshape.attributes.is_empty()
        || !g.is_constant_initializer(dims)
    {
        return None;
    }
    let gather = private(rows)?;
    if crate::gather::GatherShape::axis(gather, g.effective_opset(gather)?, 4)? != 0 {
        return None;
    }
    let &[Some(pool), Some(table)] = gather.inputs() else {
        return None;
    };
    let physical = shape(g, pool, DataType::Float32)?;
    let &[_, size, heads, width] = physical.as_slice() else {
        return None;
    };
    let &[batch, columns] = shape(g, table, DataType::Int32)?.as_slice() else {
        return None;
    };
    let logical = shape(g, output, DataType::Float32)?;
    let WeightRef::Inline(tensor) = g.initializers().get(&dims)? else {
        return None;
    };
    let time = columns.checked_mul(size)?;
    let reshaped = if transpose.is_some() {
        [batch, time, heads, width]
    } else if heads == 1 || time == 1 {
        // A singleton axis can change position without moving any elements.
        [batch, heads, time, width]
    } else {
        return None;
    };
    if logical != [batch, heads, time, width]
        || shape(g, reshape.outputs()[0]?, DataType::Float32)? != reshaped
        || shape(g, rows, DataType::Float32)? != [batch, columns, size, heads, width]
        || shape(g, dims, DataType::Int64)? != [4]
        || tensor.dtype != DataType::Int64
        || tensor.dims != [4]
        || !nxrt_ir::read_vec_le::<i64>(&tensor.data)
            .ok()?
            .into_iter()
            .eq(reshaped.map(|x| x as i64))
    {
        return None;
    }
    let mut nodes = vec![gather.id(), reshape.id()];
    nodes.extend(transpose);
    Some(Read {
        nodes,
        pool,
        table,
        physical,
        logical,
    })
}

// Attention zero-extends a short mask. Only an explicit Expand proven
// to cover the whole logical key axis can turn one column into a repeat.
// Validate the intermediate without requiring a materializable score grid.
fn mask_broadcast(
    g: &Graph,
    mask: ValueId,
    dtype: DataType,
    scores: [usize; 4],
) -> Option<(ValueId, NodeId)> {
    let n = g.node(g.value(mask).producer()?);
    let &[Some(source), Some(target)] = n.inputs() else {
        return None;
    };
    if !n.is_default_domain()
        || n.op_type != "Expand"
        || g.effective_opset(n)? < 8
        || !n.overload.is_empty()
        || !n.attributes.is_empty()
        || n.has_runtime_artifact()
        || n.outputs() != [Some(mask)]
        || g.outputs().contains(&mask)
        || !g.is_constant_initializer(target)
    {
        return None;
    }
    let WeightRef::Inline(tensor) = g.initializer(target)? else {
        return None;
    };
    let [rank] = shape(g, target, DataType::Int64)?[..] else {
        return None;
    };
    if !(1..=4).contains(&rank)
        || tensor.dtype != DataType::Int64
        || tensor.dims != [rank]
        || tensor.data.len() != rank * 8
    {
        return None;
    }
    let target = nxrt_ir::read_vec_le::<i64>(&tensor.data)
        .ok()?
        .into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .ok()?;
    let input = shape(g, source, dtype)?;
    let output = as_static_shape(g.value(mask).tensor_shape()?)?;
    // The two broadcasts prove every source axis is either singleton
    // or the corresponding score extent. Preserve per-key addressing
    // when the author expanded only the batch, head or query axes.
    // Rank zero broadcasts over every key. Expanding it to a short
    // vector still hides the suffix, so prove the full key extent too.
    (output.last() == Some(&scores[3])
        && nxrt_ir::broadcast_shapes(&input, &target).ok()? == output
        && nxrt_ir::broadcast_shapes(&output, &scores).ok()? == scores)
        .then_some((source, n.id()))
}

fn bound_column(g: &Graph, id: ValueId, index: i32) -> Option<(ValueId, NodeId)> {
    let n = g.node(g.value(id).producer()?);
    let &[Some(bounds), Some(column)] = n.inputs() else {
        return None;
    };
    if !n.is_default_domain()
        || n.op_type != "Gather"
        || g.effective_opset(n)? == 0
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || n.outputs() != [Some(id)]
        || n.attributes.len() != 1
        || n.attr("axis")?.as_int()? != 3
        || !g.is_constant_initializer(column)
        || shape(g, column, DataType::Int32)? != [1]
    {
        return None;
    }
    let WeightRef::Inline(t) = g.initializer(column)? else {
        return None;
    };
    (t.dtype == DataType::Int32 && t.dims == [1] && t.data.as_slice() == index.to_le_bytes())
        .then_some((bounds, n.id()))
}

fn mask_node<'a>(g: &'a Graph, id: ValueId, op: &str, version: u64) -> Option<&'a Node> {
    let n = g.node(g.value(id).producer()?);
    (n.is_default_domain()
        && n.op_type == op
        && g.effective_opset(n)? >= version
        && n.overload.is_empty()
        && n.attributes.is_empty()
        && !n.has_runtime_artifact()
        && n.outputs() == [Some(id)]
        && !g.outputs().contains(&id)
        && !g.value(id).is_graph_input()
        && !g.is_initializer(id))
    .then_some(n)
}

/// Prove k < end or start <= k < end over the complete key axis.
/// Both forms bind a single signed operand, with one or two words per row.
fn row_bounds(g: &Graph, mask: ValueId, scores: [usize; 4]) -> Option<(ValueId, Vec<NodeId>)> {
    let producer = |id, op: &str, version| mask_node(g, id, op, version);
    let mut nodes = Vec::new();
    let (lower, upper) = if let Some(and) = producer(mask, "And", 7) {
        let &[Some(a), Some(b)] = and.inputs() else {
            return None;
        };
        nodes.push(and.id());
        let (lower, upper) = if producer(a, "Less", 9).is_some() {
            (b, a)
        } else {
            (a, b)
        };
        (Some(lower), upper)
    } else {
        (None, mask)
    };
    let less = producer(upper, "Less", 9)?;
    let &[Some(keys), Some(ends)] = less.inputs() else {
        return None;
    };
    let width = scores[3];
    let dims = shape(g, ends, DataType::Int32)?;
    let output = as_static_shape(g.value(mask).tensor_shape()?)?;
    if dims.len() != 4
        || dims[3] != 1
        || shape(g, keys, DataType::Int32)? != [width]
        || nxrt_ir::broadcast_shapes(&dims, &[width]).ok()? != output
        || nxrt_ir::broadcast_shapes(&output, &scores).ok()? != scores
    {
        return None;
    }
    nodes.push(less.id());
    let source = if let Some(lower) = lower {
        let ge = producer(lower, "GreaterOrEqual", 12)?;
        let &[Some(k), Some(starts)] = ge.inputs() else {
            return None;
        };
        // Require both columns from the same operand in start/end
        // order. An observed intermediate keeps the original graph.
        let (bounds, start_node) = bound_column(g, starts, 0)?;
        let (other, end_node) = bound_column(g, ends, 1)?;
        let private = |v| {
            g.uses(v).len() == 1
                && !g.outputs().contains(&v)
                && !g.value(v).is_graph_input()
                && !g.is_initializer(v)
        };
        if k != keys
            || ![lower, upper, starts, ends].into_iter().all(private)
            || [lower, upper].into_iter().any(|v| {
                g.value(v).tensor_dtype() != Some(DataType::Bool)
                    || g.value(v).tensor_shape() != g.value(mask).tensor_shape()
            })
            || bounds != other
            || shape(g, starts, DataType::Int32)? != dims
            || shape(g, bounds, DataType::Int32)? != [dims[0], dims[1], dims[2], 2]
        {
            return None;
        }
        nodes.extend([ge.id(), start_node, end_node]);
        bounds
    } else {
        ends
    };
    let literal = |id| {
        if !g.is_constant_initializer(id) {
            return None;
        }
        let WeightRef::Inline(t) = g.initializer(id)? else {
            return None;
        };
        (t.dtype == DataType::Int32).then_some(t)
    };
    if let Some(ramp) = literal(keys) {
        // Constant folding can precede the private pass.
        if ramp.dims != [width]
            || ramp.data.len() != width.checked_mul(4)?
            || !ramp
                .data
                .chunks_exact(4)
                .enumerate()
                .all(|(i, bytes)| bytes == (i as i32).to_le_bytes())
        {
            return None;
        }
    } else {
        let range = producer(keys, "Range", 11)?;
        let &[Some(start), Some(stop), Some(step)] = range.inputs() else {
            return None;
        };
        for (input, value) in [(start, 0), (stop, i32::try_from(width).ok()?), (step, 1)] {
            let t = literal(input)?;
            if !t.dims.is_empty()
                || !shape(g, input, DataType::Int32)?.is_empty()
                || t.data.as_slice() != value.to_le_bytes()
            {
                return None;
            }
        }
        if g.uses(keys).len() == 1 + usize::from(lower.is_some()) {
            nodes.push(range.id());
        }
    }
    Some((source, nodes))
}

struct BoundedMask {
    bounds: ValueId,
    padding: Option<ValueId>,
    nodes: Vec<NodeId>,
}

// Factor a query-invariant key row out of an exact conjunction. Padding
// and bounds may independently broadcast batch and head axes.
fn bounded_mask(g: &Graph, mask: ValueId, scores: [usize; 4]) -> Option<BoundedMask> {
    if let Some((bounds, nodes)) = row_bounds(g, mask, scores) {
        return Some(BoundedMask {
            bounds,
            padding: None,
            nodes,
        });
    }
    let and = mask_node(g, mask, "And", 7)?;
    let &[Some(a), Some(b)] = and.inputs() else {
        return None;
    };
    for (grid, padding) in [(a, b), (b, a)] {
        if g.uses(grid).len() != 1 || g.value(grid).tensor_dtype() != Some(DataType::Bool) {
            continue;
        }
        let Some((bounds, mut nodes)) = row_bounds(g, grid, scores) else {
            continue;
        };
        let dims = shape(g, padding, DataType::Bool)?;
        let grid_shape = as_static_shape(g.value(grid).tensor_shape()?)?;
        let output = as_static_shape(g.value(mask).tensor_shape()?)?;
        if dims.len() != 4
            || dims[2] != 1
            || dims[3] != scores[3]
            || nxrt_ir::broadcast_shapes(&dims, &grid_shape).ok()? != output
            || nxrt_ir::broadcast_shapes(&output, &scores).ok()? != scores
        {
            return None;
        }
        nodes.push(and.id());
        return Some(BoundedMask {
            bounds,
            padding: Some(padding),
            nodes,
        });
    }
    None
}

struct Candidate {
    reduction: Option<NodeId>,
    mask_projection: Option<(ValueId, Vec<NodeId>)>,
    reads: [(ValueId, Vec<NodeId>); 2],
    fused: Node,
}

fn group(g: &Graph, n: &Node, subgroup: bool) -> Option<Candidate> {
    if n.op_type != "Attention" || !n.overload.is_empty() || n.has_runtime_artifact() {
        return None;
    }
    let opset = g.effective_opset(n)?;
    // Only remove the score port once its entire observable use is
    // accounted for. Ordinary Attention still rejects fourth outputs.
    let (spec, reduction) = if let [Some(y), _, _, Some(scores)] = n.outputs() {
        if !subgroup || n.attr("qk_matmul_output_mode")?.as_int()? != KvScoreMode::Masked as i64 {
            return None;
        }
        // The plugin bridge can assign SSA values to omitted optional
        // outputs. They may disappear only if neither has an observer.
        if n.outputs()[1..3]
            .iter()
            .flatten()
            .any(|&id| g.value(id).is_graph_output() || !g.uses(id).is_empty())
        {
            return None;
        }
        let (z, _) = KvScoreMode::Masked.log_normalizer(g, *scores)?;
        let id = g.value(z).producer()?;
        if g.effective_opset(g.node(id))? < 18 {
            return None;
        }
        let mut context = n.clone();
        context.set_outputs(vec![Some(*y)]);
        context.attributes.remove("qk_matmul_output_mode");
        (
            AttentionSpec::parse(&context, opset)?,
            Some((*scores, z, id)),
        )
    } else {
        (AttentionSpec::parse(n, opset)?, None)
    };
    let &[Some(q), Some(k), Some(v), ..] = n.inputs() else {
        return None;
    };
    if spec.present || spec.has_past || spec.data_rank()? != 4 {
        return None;
    }
    let (key, value) = (k, v);
    let k = read(g, key)?;
    let v = read(g, value)?;
    if k.table != v.table || k.physical[..3] != v.physical[..3] {
        return None;
    }
    let mut ports = vec![q, k.pool, v.pool];
    // Preserve tiled attention for context-only banks without live lengths.
    let query = shape(g, q, DataType::Float32)?;
    let &[batch, heads, rows, _] = query.as_slice() else {
        return None;
    };
    if rows != 1 && !spec.external_cache && reduction.is_none() {
        return None;
    }
    let scores = [batch, heads, rows, k.logical[2]];
    if let Some((id, z, _)) = reduction {
        // The unmaterialized scores can exceed the backend tensor limit.
        if g.value(id).tensor_dtype()? != DataType::Float32
            || as_static_shape(g.value(id).tensor_shape()?)? != scores
            || shape(g, z, DataType::Float32)? != [batch, heads, rows, 1]
        {
            return None;
        }
    }
    let mut mask_projection = None;
    let mut limits = None;
    let mut repeat = false;
    if let Some(&Some(mask)) = n.inputs().get(3) {
        let dtype = g.value(mask).tensor_dtype()?;
        if !matches!(dtype, DataType::Float32 | DataType::Bool) {
            return None;
        }
        let operand = if dtype == DataType::Bool
            && let Some(proof) = bounded_mask(g, mask, scores)
        {
            mask_projection = Some((mask, proof.nodes));
            limits = Some(proof.bounds);
            proof.padding
        } else if let Some((source, id)) = mask_broadcast(g, mask, dtype, scores) {
            mask_projection = Some((mask, vec![id]));
            Some(source)
        } else {
            Some(mask)
        };
        if let Some(source) = operand {
            repeat = mask_projection.is_some()
                && limits.is_none()
                && shape(g, source, dtype)?.last() == Some(&1);
            ports.push(source);
        }
    }
    let masked = ports.len() == 4;
    ports.extend(limits);
    if spec.external_cache {
        ports.push(n.inputs()[6]?);
    }
    ports.push(k.table);
    let output = n.outputs()[0]?;
    let mut fused = Node::new(
        n.id(),
        OP,
        ports.into_iter().map(Some).collect(),
        std::iter::once(output)
            .chain(reduction.map(|(_, z, _)| z))
            .collect(),
    );
    fused.set_domain(crate::drift::DRIFT_DOMAIN);
    fused.version = Some(1);
    fused.attributes.clone_from(&n.attributes);
    fused.attributes.remove("qk_matmul_output_mode");
    for (name, value) in [
        ("attention_opset", i64::try_from(opset).ok()?),
        ("has_mask", i64::from(masked)),
        ("has_bounds", i64::from(limits.is_some())),
        ("has_lengths", i64::from(spec.external_cache)),
        ("repeat_key", i64::from(repeat)),
    ] {
        fused
            .attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    Plan::decode(g, &fused, subgroup)?;
    Some(Candidate {
        reduction: reduction.map(|(_, _, id)| id),
        mask_projection,
        reads: [(key, k.nodes), (value, v.nodes)],
        fused,
    })
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "DriftIndexedAttention"
    }

    fn run(&self, g: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        if !g.subgraphs().is_empty() {
            return Ok(());
        }
        let candidates = g
            .nodes()
            .values()
            .filter_map(|n| group(g, n, self.subgroup))
            .collect::<Vec<_>>();
        if !candidates.is_empty() {
            // Drop each shared projection exactly once and only when
            // every consumer bypasses it, including other mask readers.
            let replaced = candidates
                .iter()
                .flat_map(|c| {
                    (1..=if c.mask_projection.is_some() { 3 } else { 2 })
                        .map(|port| (c.fused.id(), port))
                })
                .collect::<std::collections::HashSet<_>>();
            let private = |view| g.uses(view).iter().all(|edge| replaced.contains(edge));
            let mut seen = std::collections::HashSet::new();
            let groups = candidates
                .into_iter()
                .map(|candidate| {
                    let mut nodes = vec![candidate.fused.id()];
                    nodes.extend(candidate.reduction);
                    if let Some((mask, chain)) = candidate.mask_projection
                        && seen.insert(mask)
                        && private(mask)
                    {
                        nodes.extend(chain);
                    }
                    for (view, chain) in candidate.reads {
                        if seen.insert(view) && private(view) {
                            nodes.extend(chain);
                        }
                    }
                    (nodes, candidate.fused)
                })
                .collect();
            g.try_replace_node_groups(groups, Some((crate::drift::DRIFT_DOMAIN, 1)))?;
        }
        Ok(())
    }
}

// One independent bitset per logical mask row. Clear the unused high bits
// so a short mask excludes the rest of the last word, even before lengths.
pub(super) fn pack_visibility(values: &[u8], keys: usize) -> Vec<i32> {
    let mut words = Vec::with_capacity(values.len() / keys * keys.div_ceil(32));
    for row in values.chunks_exact(keys) {
        for chunk in row.chunks(32) {
            let mut word = 0;
            for (bit, &visible) in chunk.iter().enumerate() {
                word |= i32::from(visible != 0) << bit;
            }
            words.push(word);
        }
    }
    words
}

impl Pages {
    // Borrow the usual nonnegative INT32 table, including shared Metal
    // allocations. Only ONNX negative indices need a translated buffer.
    pub(super) fn indices<'a>(
        &self,
        view: &'a TensorView<'_>,
    ) -> Result<std::borrow::Cow<'a, [i32]>> {
        use std::borrow::Cow;
        let count = view.validate()?;
        let data = view.data_ptr::<i32>();
        if view.dtype != DataType::Int32
            || !view.device.is_host_accessible()
            || !view.is_contiguous()
            || !data.is_aligned()
            || data.is_null()
        {
            return Err(EpError::KernelFailed(
                "ML Drift indexed Attention requires a contiguous Host INT32 block table".into(),
            ));
        }
        // SAFETY: the dense, aligned table stays borrowed until synchronous completion.
        let rows = unsafe { std::slice::from_raw_parts(data, count) };
        if rows.iter().all(|&row| (0..self.count).contains(&row)) {
            Ok(Cow::Borrowed(rows))
        } else {
            crate::gather::normalize_indices(view, self.count).map(Cow::Owned)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, TensorData, static_shape};

    fn dimensions(d: [i64; 4]) -> WeightRef {
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![4],
            d.into_iter().flat_map(i64::to_le_bytes).collect(),
        )))
    }

    // Two query heads, unequal K/V widths and an index crossing an int4 boundary.
    fn graph() -> Graph {
        with_heads(1, 2)
    }

    fn with_rows(rows: usize) -> Graph {
        let mut g = graph();
        let (q, y) = (g.inputs()[0], g.outputs()[0]);
        g.value_mut(q).set_shape(static_shape([2, 2, rows, 4]));
        g.value_mut(y).set_shape(static_shape([2, 2, rows, 3]));
        g
    }

    fn with_heads(heads: usize, queries: usize) -> Graph {
        with_pages(heads, queries, 2)
    }

    fn with_pages(heads: usize, queries: usize, size: usize) -> Graph {
        with_depth(heads, queries, size, 4)
    }

    fn with_depth(heads: usize, queries: usize, size: usize, depth: usize) -> Graph {
        let keys = 3 * size;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let q = g.create_value(DataType::Float32, static_shape([2, queries, 1, depth]));
        let table = g.create_value(DataType::Int32, static_shape([2, 3]));
        g.add_input(q);
        g.add_input(table);
        let [k, v] = [depth, 3].map(|width| {
            let pool = g.create_value(DataType::Float32, static_shape([3, size, heads, width]));
            g.add_input(pool);
            let x = g.create_value(DataType::Float32, static_shape([2, 3, size, heads, width]));
            g.insert_node(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(pool), Some(table)],
                vec![x],
            ));
            let dims = g.create_value(DataType::Int64, static_shape([4]));
            let shape = if heads == 1 {
                [2, 1, keys, width]
            } else {
                [2, keys, heads, width]
            };
            g.set_initializer(dims, dimensions(shape.map(|n| n as i64)));
            let y = g.create_value(DataType::Float32, static_shape(shape));
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(x), Some(dims)],
                vec![y],
            ));
            if heads == 1 {
                return y;
            }
            let z = g.create_value(DataType::Float32, static_shape([2, heads, keys, width]));
            let mut t = Node::new(NodeId(0), "Transpose", vec![Some(y)], vec![z]);
            t.attributes
                .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(t);
            z
        });
        let out = g.create_value(DataType::Float32, static_shape([2, queries, 1, 3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![out],
        ));
        g.add_output(out);
        g
    }

    fn rewrite(g: &mut Graph) {
        Fuse { subgroup: false }
            .run(g, &PassContext::new())
            .unwrap();
        g.validate().unwrap();
    }

    #[test]
    fn shared_views_disappear_only_after_the_last_indexed_reader() {
        for external in [false, true] {
            let mut g = with_heads(2, 4);
            let first = g.node(g.value(g.outputs()[0]).producer().unwrap());
            let mut inputs = first.inputs().to_vec();
            let key = inputs[1].unwrap();
            let lengths = g.create_value(DataType::Int64, static_shape([2]));
            g.add_input(lengths);
            inputs.extend([None, None, None, Some(lengths)]);
            let out = g.create_value(DataType::Float32, static_shape([2, 4, 1, 3]));
            let mut other = Node::new(NodeId(0), "Attention", inputs, vec![out]);
            other
                .attributes
                .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
            other
                .attributes
                .insert("left_window_size".into(), nxrt_ir::Attribute::Int(1));
            g.insert_node(other);
            g.add_output(out);
            if external {
                let copy = g.create_value(DataType::Float32, g.value(key).shape().to_vec());
                g.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(key)],
                    vec![copy],
                ));
                g.add_output(copy);
            }
            rewrite(&mut g);
            assert_eq!(
                g.nodes()
                    .values()
                    .filter(|n| Plan::resolve(&g, n).is_some())
                    .count(),
                2
            );
            assert_eq!(
                g.nodes().values().filter(|n| n.op_type == "Gather").count(),
                usize::from(external)
            );
            if external {
                assert!(g.value(key).producer().is_some());
            }
        }
    }

    #[test]
    fn private_reads_keep_the_dynamic_table_across_reload() {
        let mut g = graph();
        let [q, t, k, v] = *g.inputs() else { panic!() };
        crate::drift::rewrite::controlled(&Fuse { subgroup: false }, &mut g);
        assert_eq!(g.num_nodes(), 1);
        let n = g.nodes().values().next().unwrap();
        assert_eq!(n.inputs(), [Some(q), Some(k), Some(v), Some(t)]);
        let plan = Plan::resolve(&g, n).unwrap();
        assert_eq!(plan.output, [2, 2, 1, 3]);
        let mut untrusted = Node::new(n.id(), OP, n.inputs().to_vec(), g.outputs().to_vec());
        untrusted.set_domain(crate::drift::DRIFT_DOMAIN);
        assert!(Plan::resolve(&g, &untrusted).is_none());
        let expected = plan.geometry;
        drop(plan);
        let g = crate::drift::rewrite::reload(g);
        let call = g.nodes().values().next().unwrap();
        assert_eq!(Plan::resolve(&g, call).unwrap().geometry, expected);
        let mut bad = call.clone();
        bad.attributes
            .insert("has_bounds".into(), nxrt_ir::Attribute::Int(1));
        assert!(Plan::resolve(&g, &bad).is_none());
        let mut bad = call.clone();
        bad.set_input(3, call.inputs()[0]);
        assert!(Plan::resolve(&g, &bad).is_none());
    }

    #[test]
    fn grouped_and_independent_heads_require_a_proven_axis_order() {
        for (heads, queries) in [(2, 4), (3, 3), (6, 12)] {
            let mut g = with_heads(heads, queries);
            rewrite(&mut g);
            assert_eq!(g.num_nodes(), 1);
            let plan = Plan::resolve(&g, g.nodes().values().next().unwrap()).unwrap();
            assert_eq!(plan.geometry[..3], [2, queries as i32, heads as i32]);
            assert_eq!(plan.inputs[2], [3, 2, heads, 3]);
        }
        // Six heads and six rows. All three mutations preserve shape.
        for case in 0..3 {
            let mut g = with_heads(6, 12);
            let attention = g.value(g.outputs()[0]).producer().unwrap();
            let y = g.node(attention).inputs()[1].unwrap();
            let transpose = g.value(y).producer().unwrap();
            let x = g.node(transpose).inputs()[0].unwrap();
            match case {
                0 => {
                    g.node_mut(transpose)
                        .attributes_mut()
                        .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 1, 2, 3]));
                }
                1 => {
                    g.replace_input(attention, 1, Some(x));
                    g.remove_node(transpose);
                }
                _ => g.add_output(x),
            }
            let before = g.num_nodes();
            rewrite(&mut g);
            assert_eq!(g.num_nodes(), before);
        }
    }

    fn expand_row(g: &mut Graph, row: ValueId, grid: [usize; 4]) -> ValueId {
        let target = g.create_value(DataType::Int64, static_shape([4]));
        g.set_initializer(target, dimensions(grid.map(|n| n as i64)));
        let mask = g.create_value(g.value(row).dtype(), static_shape(grid));
        g.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(row), Some(target)],
            vec![mask],
        ));
        mask
    }

    #[test]
    fn packed_masks_keep_rows_independent_and_zero_extend() {
        assert_eq!(pack_visibility(&[255], 1), [1]);
        let mut mask = [0; 66];
        for i in [0, 31, 32, 34, 64] {
            mask[i] = 2;
        }
        assert_eq!(
            pack_visibility(&mask, 33),
            [i32::MIN + 1, 1, i32::MIN + 2, 0]
        );
        let words = pack_visibility(&[1; 32768], 32768);
        assert_eq!(words.len() * size_of::<i32>(), 4096);
        assert!(words.iter().all(|&word| word == -1));
    }

    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn metal_packed_visibility_crosses_word_and_vector_boundaries() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
        let backend = Arc::new(Backend::load(&path)?);
        let host = DeviceId::cpu();
        let q = [1_f32; 16];
        let k = [1_f32; 192 * 4];
        let v: Vec<_> = (1..=192).flat_map(|i| [i as f32; 3]).collect();
        let indices = [0, 1, 2, 0, 1, 2];
        let mut bits = [0u8; 4 * 129];
        for (row, key) in [31, 32, 127, 128].into_iter().enumerate() {
            bits[row * 129 + key] = 255;
        }
        let mut padding = [0u8; 192];
        padding[157] = 1;
        // A scalar, a short vector, an expanded padding row and per-head masks.
        for (shape, strides, data, expected) in [
            (&[][..], &[][..], &[1u8][..], [96.5; 4]),
            (&[1], &[1], &[1], [1.; 4]),
            (&[192], &[1], &padding, [158.; 4]),
            (
                &[2, 2, 1, 129],
                &[258, 129, 129, 1],
                &bits,
                [32., 33., 128., 129.],
            ),
        ] {
            let mut g = with_pages(1, 2, 64);
            let mask = g.create_value(DataType::Bool, static_shape(shape.iter().copied()));
            g.add_input(mask);
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.push(Some(if shape == [192] {
                expand_row(&mut g, mask, [2, 2, 1, 192])
            } else {
                mask
            }));
            g.set_node_inputs(id, inputs);
            rewrite(&mut g);
            assert_eq!(g.num_nodes(), 1);
            let plan = reloaded_plan(g, &backend);
            let kernel = plan.prepare(backend.clone())?;
            let fp = DataType::Float32;
            let mut out = [f32::NAN; 12];
            kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(q.as_ptr().cast()),
                        fp,
                        &[2, 2, 1, 4],
                        &[8, 4, 4, 1],
                        host,
                    ),
                    TensorView::new(
                        DevicePtr(k.as_ptr().cast()),
                        fp,
                        &[3, 64, 1, 4],
                        &[256, 4, 4, 1],
                        host,
                    ),
                    TensorView::new(
                        DevicePtr(v.as_ptr().cast()),
                        fp,
                        &[3, 64, 1, 3],
                        &[192, 3, 3, 1],
                        host,
                    ),
                    TensorView::new(
                        DevicePtr(data.as_ptr().cast()),
                        DataType::Bool,
                        shape,
                        strides,
                        host,
                    ),
                    table(&indices),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out.as_mut_ptr().cast()),
                    fp,
                    &[2, 2, 1, 3],
                    &[6, 3, 3, 1],
                    host,
                )],
            )?;
            for (row, want) in out.chunks_exact(3).zip(expected) {
                assert!(
                    row.iter().all(|&x| (x - want).abs() < 1e-4),
                    "{shape:?} {out:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn only_proven_full_key_expansions_repeat_one_column() {
        for (keys, literal, exposed, dynamic) in [
            (6, 6, false, false),
            (1, 1, false, false),
            (6, 1, false, false),
            (6, 6, true, false),
            (6, 6, false, true),
        ] {
            let mut g = graph();
            let source = g.create_value(DataType::Bool, static_shape([2, 2, 1, 1]));
            g.add_input(source);
            let target = g.create_value(DataType::Int64, static_shape([4]));
            g.set_initializer(target, dimensions([2, 2, 1, literal]));
            if dynamic {
                g.add_input(target);
            }
            let mask = g.create_value(DataType::Bool, static_shape([2, 2, 1, keys]));
            g.insert_node(Node::new(
                NodeId(0),
                "Expand",
                vec![Some(source), Some(target)],
                vec![mask],
            ));
            if exposed {
                g.add_output(mask);
            }
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.push(Some(mask));
            g.set_node_inputs(id, inputs.clone());
            let other = g.create_value(DataType::Float32, static_shape([2, 2, 1, 3]));
            g.insert_node(Node::new(NodeId(0), "Attention", inputs, vec![other]));
            g.add_output(other);
            rewrite(&mut g);
            let fold = keys == 6 && literal == 6 && !exposed && !dynamic;
            assert_eq!(g.num_nodes(), if fold { 2 } else { 3 });
            for node in g.nodes().values().filter(|n| n.op_type == OP) {
                let plan = Plan::resolve(&g, node).unwrap();
                assert_eq!(node.inputs()[3], Some(if fold { source } else { mask }));
                assert_eq!(plan.inputs[3], [2, 2, 1, if fold { 1 } else { keys }]);
                assert_eq!(plan.geometry[11], i32::from(fold));
            }
        }
    }

    #[test]
    fn indexed_masks_distinguish_visibility_from_bias() {
        for dtype in [DataType::Bool, DataType::Float32, DataType::Int32] {
            let mut g = with_heads(2, 4);
            let mask = g.create_value(dtype, static_shape([2, 1, 1, 6]));
            g.add_input(mask);
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.push(Some(mask));
            g.set_node_inputs(id, inputs);
            rewrite(&mut g);
            if dtype == DataType::Int32 {
                assert_eq!(g.node(id).op_type, "Attention");
            } else {
                assert_eq!(g.num_nodes(), 1);
                let plan = Plan::resolve(&g, g.nodes().values().next().unwrap()).unwrap();
                assert_eq!(plan.pages.mask_storage.dtype(), dtype);
            }
        }
    }

    #[test]
    fn indexed_lengths_require_one_int64_per_batch_member() {
        for (dtype, count) in [
            (DataType::Int64, 2),
            (DataType::Int64, 1),
            (DataType::Int32, 2),
        ] {
            for (rows, masked) in [(1, true), (1, false), (4, true), (4, false)] {
                let mut g = with_rows(rows);
                let id = g.value(g.outputs()[0]).producer().unwrap();
                let mut inputs = g.node(id).inputs().to_vec();
                inputs.resize(6, None);
                if masked {
                    let mask = g.create_value(DataType::Bool, static_shape([2, 1, 1, 6]));
                    g.add_input(mask);
                    inputs[3] = Some(mask);
                }
                let lengths = g.create_value(dtype, static_shape([count]));
                g.add_input(lengths);
                inputs.push(Some(lengths));
                g.set_node_inputs(id, inputs);
                rewrite(&mut g);
                if dtype == DataType::Int64 && count == 2 {
                    assert_eq!(g.num_nodes(), 1);
                    let n = g.nodes().values().next().unwrap();
                    let plan = Plan::resolve(&g, n).unwrap();
                    assert!(plan.external_cache);
                    assert_eq!(plan.geometry[3], rows as i32);
                    assert_eq!(plan.inputs.len(), 5 + usize::from(masked));
                    assert_eq!(n.inputs()[3 + usize::from(masked)], Some(lengths));
                } else {
                    assert_eq!(g.node(id).op_type, "Attention");
                }
            }
        }
    }

    fn oversized_grid(depth: usize) -> Graph {
        let mut g = with_depth(1, 2, 65536, depth);
        let (q, y) = (g.inputs()[0], g.outputs()[0]);
        g.value_mut(q).set_shape(static_shape([2, 2, 4096, depth]));
        g.value_mut(y).set_shape(static_shape([2, 2, 4096, 3]));
        let id = g.value(y).producer().unwrap();
        let mut inputs = g.node(id).inputs().to_vec();
        inputs.resize(6, None);
        let lengths = g.create_value(DataType::Int64, static_shape([2]));
        g.add_input(lengths);
        inputs.push(Some(lengths));
        g.set_node_inputs(id, inputs);
        g
    }

    fn with_bounds(page: usize, rows: usize, folded: bool, interval: bool) -> Graph {
        let mut g = with_pages(1, 2, page);
        let (q, y) = (g.inputs()[0], g.outputs()[0]);
        g.value_mut(q).set_shape(static_shape([2, 2, rows, 4]));
        g.value_mut(y).set_shape(static_shape([2, 2, rows, 3]));
        let width = 3 * page;
        let keys = g.create_value(DataType::Int32, static_shape([width]));
        let literal = |dims, data| {
            WeightRef::Inline(Arc::new(TensorData::from_raw(DataType::Int32, dims, data)))
        };
        if folded {
            g.set_initializer(
                keys,
                literal(
                    vec![width],
                    (0..width as i32).flat_map(i32::to_le_bytes).collect(),
                ),
            );
        } else {
            let args = [0, width as i32, 1].map(|n| {
                let v = g.create_value(DataType::Int32, static_shape([]));
                g.set_initializer(v, literal(vec![], n.to_le_bytes().to_vec()));
                Some(v)
            });
            g.insert_node(Node::new(NodeId(0), "Range", args.to_vec(), vec![keys]));
        }
        let columns = if interval { 2 } else { 1 };
        let bounds = g.create_value(DataType::Int32, static_shape([2, 2, rows, columns]));
        let lengths = g.create_value(DataType::Int64, static_shape([2]));
        g.add_input(bounds);
        g.add_input(lengths);
        let mut compare = |op, column: i32| {
            let limit = if interval {
                let index = g.create_value(DataType::Int32, static_shape([1]));
                g.set_initializer(index, literal(vec![1], column.to_le_bytes().to_vec()));
                let v = g.create_value(DataType::Int32, static_shape([2, 2, rows, 1]));
                let mut n = Node::new(
                    NodeId(0),
                    "Gather",
                    vec![Some(bounds), Some(index)],
                    vec![v],
                );
                n.attributes
                    .insert("axis".into(), nxrt_ir::Attribute::Int(3));
                g.insert_node(n);
                v
            } else {
                bounds
            };
            let mask = g.create_value(DataType::Bool, static_shape([2, 2, rows, width]));
            g.insert_node(Node::new(
                NodeId(0),
                op,
                vec![Some(keys), Some(limit)],
                vec![mask],
            ));
            mask
        };
        let upper = compare("Less", 1);
        let mask = if interval {
            let lower = compare("GreaterOrEqual", 0);
            let mask = g.create_value(DataType::Bool, static_shape([2, 2, rows, width]));
            g.insert_node(Node::new(
                NodeId(0),
                "And",
                vec![Some(upper), Some(lower)],
                vec![mask],
            ));
            mask
        } else {
            upper
        };
        let id = g.value(y).producer().unwrap();
        let mut inputs = g.node(id).inputs().to_vec();
        inputs.extend([Some(mask), None, None, Some(lengths)]);
        g.set_node_inputs(id, inputs);
        g
    }

    #[test]
    fn row_ends_require_exact_ramp_and_private_strict_comparison() {
        for folded in [false, true] {
            for case in 0..5 {
                let mut g = with_bounds(2, 3, folded, false);
                let id = g.value(g.outputs()[0]).producer().unwrap();
                let mask = g.node(id).inputs()[3].unwrap();
                let less = g.value(mask).producer().unwrap();
                let keys = g.node(less).inputs()[0].unwrap();
                match case {
                    0 => (),
                    1 => g.node_mut(less).set_op_type("LessOrEqual"),
                    2 => g.add_output(mask),
                    3 if folded => g.set_initializer(
                        keys,
                        WeightRef::Inline(Arc::new(TensorData::from_raw(
                            DataType::Int32,
                            vec![6],
                            vec![0; 24],
                        ))),
                    ),
                    3 => {
                        let range = g.value(keys).producer().unwrap();
                        let step = g.node(range).inputs()[2];
                        g.replace_input(range, 0, step);
                    }
                    _ => {
                        let ends = g.node(less).inputs()[1];
                        g.set_node_inputs(less, vec![ends, Some(keys)]);
                    }
                }
                rewrite(&mut g);
                let node = g.node(g.value(g.outputs()[0]).producer().unwrap());
                let plan = Plan::resolve(&g, node).unwrap();
                assert_eq!(plan.pages.bounds.is_some_and(|d| d[3] == 1), case == 0);
                assert_eq!(g.num_nodes() == 1, case == 0);
                if case != 0 {
                    assert_eq!(node.inputs()[3], Some(mask));
                }
            }
        }
    }

    #[test]
    fn intervals_require_private_exact_columns_and_comparisons() {
        for folded in [false, true] {
            for case in 0..8 {
                let mut g = with_bounds(2, 3, folded, true);
                let producer = |v| g.value(v).producer().unwrap();
                let att = producer(g.outputs()[0]);
                let mask = g.node(att).inputs()[3].unwrap();
                let and = g.node(producer(mask));
                let upper = and.inputs()[0].unwrap();
                let lower = and.inputs()[1].unwrap();
                let ge = producer(lower);
                let start = g.node(ge).inputs()[1].unwrap();
                let col = producer(start);
                let end = g.node(producer(upper)).inputs()[1];
                match case {
                    0 => (),
                    1 => g.add_output(lower),
                    2 => g.add_output(start),
                    3 => g.node_mut(ge).set_op_type("Greater"),
                    4 => {
                        g.replace_input(ge, 1, end);
                    }
                    5 => {
                        g.node_mut(col)
                            .attributes_mut()
                            .insert("axis".into(), nxrt_ir::Attribute::Int(1));
                    }
                    6 => {
                        let axis = g.node(col).inputs()[1].unwrap();
                        g.set_initializer(
                            axis,
                            WeightRef::Inline(Arc::new(TensorData::from_raw(
                                DataType::Int32,
                                vec![1],
                                1i32.to_le_bytes().to_vec(),
                            ))),
                        );
                    }
                    _ => {
                        let other = g.create_value(DataType::Int32, static_shape([2, 2, 3, 2]));
                        g.add_input(other);
                        g.replace_input(col, 0, Some(other));
                    }
                }
                rewrite(&mut g);
                let node = g.node(g.value(g.outputs()[0]).producer().unwrap());
                let plan = Plan::resolve(&g, node).unwrap();
                assert_eq!(plan.pages.bounds.is_some_and(|d| d[3] == 2), case == 0);
                assert_eq!(g.num_nodes() == 1, case == 0);
                if case != 0 {
                    assert_eq!(node.inputs()[3], Some(mask));
                }
            }
        }
    }

    fn add_padding(g: &mut Graph, rows: usize, width: usize, reverse: bool) -> (ValueId, ValueId) {
        let att = g.value(g.outputs()[0]).producer().unwrap();
        let grid = g.node(att).inputs()[3].unwrap();
        let padding = g.create_value(DataType::Bool, static_shape([1, 2, rows, width]));
        g.add_input(padding);
        let out = g.create_value(
            DataType::Bool,
            g.value(grid).tensor_shape().unwrap().to_vec(),
        );
        let mut inputs = vec![Some(grid), Some(padding)];
        if reverse {
            inputs.reverse();
        }
        g.insert_node(Node::new(NodeId(0), "And", inputs, vec![out]));
        g.replace_input(att, 3, Some(out));
        (grid, out)
    }

    #[test]
    fn indexed_bounds_factor_only_private_broadcast_padding() {
        for interval in [false, true] {
            for case in 0..6 {
                let mut g = with_bounds(16, 3, false, interval);
                let (grid, out) = add_padding(
                    &mut g,
                    if case == 2 { 3 } else { 1 },
                    if case == 3 { 1 } else { 48 },
                    case == 1,
                );
                if case == 4 {
                    g.add_output(grid);
                }
                if case == 5 {
                    g.add_output(out);
                }
                rewrite(&mut g);
                let node = g.node(g.value(g.outputs()[0]).producer().unwrap());
                let p = Plan::resolve(&g, node).unwrap();
                assert_eq!(p.pages.bounds.is_some(), case <= 1);
                assert_eq!(g.num_nodes() == 1, case <= 1);
                if case <= 1 {
                    assert_eq!(p.mask, Some([1, 2, 1, 48]));
                    assert_eq!(p.inputs[4], [2, 2, 3, 1 + usize::from(interval)]);
                } else {
                    assert_eq!(node.inputs()[3], Some(out));
                }
            }
        }
    }

    #[test]
    fn streaming_broadcast_padding_skips_an_oversized_combined_grid() {
        for right in [None, Some(3)] {
            let mut g = with_bounds(65536, 4096, false, true);
            if let Some(distance) = right {
                let id = g.value(g.outputs()[0]).producer().unwrap();
                g.node_mut(id).attributes_mut().insert(
                    "right_window_size".into(),
                    nxrt_ir::Attribute::Int(distance),
                );
            }
            add_padding(&mut g, 1, 3 * 65536, true);
            Fuse { subgroup: true }
                .run(&mut g, &PassContext::new())
                .unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes(), 1);
            let p = Plan::resolve(&g, g.nodes().values().next().unwrap()).unwrap();
            assert_eq!(p.inputs[3], [1, 2, 1, 3 * 65536]);
            assert_eq!(p.inputs[4], [2, 2, 4096, 2]);
            assert_eq!(p.geometry[8] & 1, i32::from(right.is_some()));
            assert_eq!(p.geometry[14], right.unwrap_or(0) as i32);
        }
    }

    #[test]
    fn streaming_row_bounds_never_require_an_addressable_visibility_grid() {
        for (interval, columns) in [(false, 1), (true, 2)] {
            let mut g = with_bounds(65536, 4096, false, interval);
            Fuse { subgroup: true }
                .run(&mut g, &PassContext::new())
                .unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes(), 1);
            let p = Plan::resolve(&g, g.nodes().values().next().unwrap()).unwrap();
            assert_eq!(p.pages.bounds, Some([2, 2, 4096, columns as i32]));
            assert_eq!(p.inputs[3], [2, 2, 4096, columns]);
        }
    }

    #[test]
    #[ignore = "requires a built Drift Metal backend with subgroup support"]
    fn metal_row_bounds_clip_signed_limits_on_both_indexed_paths() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
        let backend = Arc::new(Backend::load(&path)?);
        assert!(backend.builder_api.supports_subgroup());
        for (page, interval) in [(16usize, false), (256, false), (16, true), (256, true)] {
            let mut g = with_bounds(page, 3, false, interval);
            Fuse { subgroup: true }
                .run(&mut g, &PassContext::new())
                .unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes(), 1);
            let plan = reloaded_plan(g, &backend);
            assert_eq!(
                plan.pages.bounds,
                Some([2, 2, 3, if interval { 2 } else { 1 }])
            );
            let kernel = plan.prepare(backend.clone())?;
            let q = [0f32; 48];
            let k = vec![0f32; 3 * page * 4];
            let v: Vec<_> = [2f32, 6., 10.]
                .into_iter()
                .flat_map(|x| std::iter::repeat_n(x, page * 3))
                .collect();
            let table = [0i32, 1, 2, 2, 1, 0];
            let lengths = [2 * page as i64, page as i64];
            let p = page as i32;
            let ends = [i32::MIN, p, 2 * p, i32::MAX, 1, 0, p, 0, i32::MAX, 0, 1, -1];
            let (mut words, mut expected) = if interval {
                let starts = [0, i32::MIN, p, i32::MAX, -1, 0, p - 1, p, p, 0, 1, -2];
                let pairs = starts
                    .into_iter()
                    .zip(ends)
                    .flat_map(|(a, b)| [a, b])
                    .collect::<Vec<_>>();
                (pairs, [0., 2., 6., 0., 2., 0., 10., 0., 0., 0., 0., 0.])
            } else {
                (
                    ends.to_vec(),
                    [0., 2., 4., 4., 2., 0., 10., 0., 10., 0., 10., 0.],
                )
            };
            let stride = words.len() / 4;
            for _ in 0..2 {
                let fp = DataType::Float32;
                let output = stream_tests::run(
                    &plan,
                    kernel.as_ref(),
                    &[
                        (q.as_ptr().cast(), fp),
                        (k.as_ptr().cast(), fp),
                        (v.as_ptr().cast(), fp),
                        (words.as_ptr().cast(), DataType::Int32),
                        (lengths.as_ptr().cast(), DataType::Int64),
                        (table.as_ptr().cast(), DataType::Int32),
                    ],
                )?;
                for (row, want) in output.chunks_exact(3).zip(expected) {
                    assert_eq!(row, [want; 3], "page {page}");
                }
                // Swap the heads independently because batch lengths differ.
                for (input, reference) in words
                    .chunks_exact_mut(stride * 2)
                    .zip(expected.chunks_exact_mut(6))
                {
                    input.rotate_left(stride);
                    reference.rotate_left(3);
                }
            }
        }
        Ok(())
    }

    fn with_normalizer(mut g: Graph, axis: i64, placeholders: bool) -> Graph {
        let y = g.outputs()[0];
        let id = g.value(y).producer().unwrap();
        let [b, h, u, _] = as_static_shape(g.value(y).tensor_shape().unwrap()).unwrap()[..] else {
            unreachable!()
        };
        let k = g.node(id).inputs()[1].unwrap();
        let keys = as_static_shape(g.value(k).tensor_shape().unwrap()).unwrap()[2];
        let scores = g.create_value(DataType::Float32, static_shape([b, h, u, keys]));
        let [key, value] = [4, 3].map(|width| {
            placeholders
                .then(|| g.create_value(DataType::Float32, static_shape([b, 1, keys, width])))
        });
        g.set_node_outputs(id, vec![Some(y), key, value, Some(scores)]);
        g.node_mut(id)
            .attributes_mut()
            .insert("qk_matmul_output_mode".into(), nxrt_ir::Attribute::Int(2));
        let axes = g.create_value(DataType::Int64, static_shape([1]));
        g.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                axis.to_le_bytes().to_vec(),
            ))),
        );
        let z = g.create_value(DataType::Float32, static_shape([b, h, u, 1]));
        g.insert_node(Node::new(
            NodeId(0),
            "ReduceLogSumExp",
            vec![Some(scores), Some(axes)],
            vec![z],
        ));
        g.add_output(z);
        g
    }

    #[test]
    fn streaming_proves_the_entire_score_use_and_preserves_both_outputs() {
        for (mut g, subgroup, accept) in [
            (with_normalizer(graph(), -1, false), true, true),
            (with_normalizer(with_rows(3), 3, true), true, true),
            (with_normalizer(oversized_grid(4), -1, false), true, true),
            (with_normalizer(oversized_grid(129), -1, false), true, false),
            (with_normalizer(graph(), -1, false), false, false),
            (with_normalizer(graph(), 2, false), true, false),
        ] {
            let original = g.outputs().to_vec();
            let nodes = g.num_nodes();
            Fuse { subgroup }.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            assert_eq!(g.outputs(), original);
            assert_eq!(g.num_nodes(), if accept { 1 } else { nodes });
            if accept {
                let node = g.node(g.value(original[0]).producer().unwrap());
                assert_eq!(node.outputs(), [Some(original[0]), Some(original[1])]);
                assert!(Plan::resolve(&g, node).unwrap().pages.log_normalizer);
            }
        }
    }

    #[test]
    fn streaming_never_hides_an_observed_present_or_score() {
        for port in 1..=3 {
            for public in [true, false] {
                let mut g = with_normalizer(graph(), -1, true);
                let id = g.value(g.outputs()[0]).producer().unwrap();
                let v = g.node(id).outputs()[port].unwrap();
                if public {
                    g.add_output(v);
                } else {
                    let shape = g.value(v).tensor_shape().unwrap().to_vec();
                    let copy = g.create_value(DataType::Float32, shape);
                    g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(v)], vec![copy]));
                    g.add_output(copy);
                }
                assert!(group(&g, g.node(id), true).is_none());
            }
        }
        let mut g = with_normalizer(graph(), -1, true);
        let id = g.value(g.outputs()[0]).producer().unwrap();
        for mode in [0, 1, 3] {
            g.node_mut(id).attributes_mut().insert(
                "qk_matmul_output_mode".into(),
                nxrt_ir::Attribute::Int(mode),
            );
            assert!(group(&g, g.node(id), true).is_none());
        }
    }

    #[test]
    fn only_streaming_can_exceed_the_materialized_score_limit() {
        // The logical score count exceeds i32::MAX. All ports still fit.
        for (subgroup, depth, fused) in [(false, 4, false), (true, 4, true), (true, 129, false)] {
            let mut g = oversized_grid(depth);
            Fuse { subgroup }.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes() == 1, fused);
        }
    }

    #[test]
    fn scalar_addressing_requires_known_rank_and_full_expansion() {
        for (known, keys) in [(false, None), (false, Some(6)), (true, Some(1))] {
            let mut g = graph();
            let source = g.create_value(DataType::Bool, vec![]);
            g.add_input(source);
            if !known {
                g.value_mut(source).clear_shape();
            }
            let mask = keys.map_or(source, |k| expand_row(&mut g, source, [2, 2, 1, k]));
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.push(Some(mask));
            g.set_node_inputs(id, inputs);
            rewrite(&mut g);
            if keys.is_none() {
                assert_eq!(g.node(id).op_type, "Attention");
            } else {
                // Keep the Expand. A one-key result still excludes the
                // other keys even when it was produced from a scalar.
                let node = g.node(g.value(g.outputs()[0]).producer().unwrap());
                let plan = Plan::resolve(&g, node).unwrap();
                assert_eq!(node.inputs()[3], Some(mask));
                assert_eq!(plan.geometry[11], 0);
            }
        }
    }

    #[test]
    fn scalar_masks_stream_without_a_materializable_score_grid() {
        for dtype in [DataType::Bool, DataType::Float32] {
            for expanded in [false, true] {
                for subgroup in [false, true] {
                    let mut g = oversized_grid(4);
                    let scalar = g.create_value(dtype, vec![]);
                    g.add_input(scalar);
                    let mask = if expanded {
                        expand_row(&mut g, scalar, [2, 2, 4096, 196608])
                    } else {
                        scalar
                    };
                    let id = g.value(g.outputs()[0]).producer().unwrap();
                    g.replace_input(id, 3, Some(mask));
                    let before = g.num_nodes();
                    Fuse { subgroup }.run(&mut g, &PassContext::new()).unwrap();
                    g.validate().unwrap();
                    if !subgroup {
                        assert_eq!(g.num_nodes(), before);
                        continue;
                    }
                    assert_eq!(g.num_nodes(), 1, "{dtype:?}, expanded={expanded}");
                    let node = g.nodes().values().next().unwrap();
                    let plan = Plan::resolve(&g, node).unwrap();
                    assert_eq!(node.inputs()[3], Some(scalar));
                    assert!(plan.inputs[3].is_empty());
                    assert_eq!(plan.mask, Some([1; 4]));
                    assert_eq!(plan.geometry[11], 1);
                    assert_eq!(plan.pages.mask_storage.dtype(), dtype);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a built Drift Metal backend with subgroup support"]
    fn metal_expanded_scalar_rebinds_over_paged_prefixes() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
        let backend = Arc::new(Backend::load(&path)?);
        assert!(backend.builder_api.supports_subgroup());
        const PAGE: usize = 16_384;
        let q = [0f32; 16];
        let k = vec![0f32; 3 * PAGE * 4];
        let v: Vec<_> = [2f32, 6., 10.]
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, PAGE * 3))
            .collect();
        let table = [0i32, 1, 2, 2, 1, 0];
        let lengths = [2 * PAGE as i64, PAGE as i64];
        let fp = DataType::Float32;
        for dtype in [DataType::Bool, fp] {
            let mut g = with_pages(1, 2, PAGE);
            let scalar = g.create_value(dtype, vec![]);
            g.add_input(scalar);
            let grid = expand_row(&mut g, scalar, [2, 2, 1, 3 * PAGE]);
            let end = g.create_value(DataType::Int64, static_shape([2]));
            g.add_input(end);
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.extend([Some(grid), None, None, Some(end)]);
            g.set_node_inputs(id, inputs);
            Fuse { subgroup: true }
                .run(&mut g, &PassContext::new())
                .unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes(), 1);
            let plan = reloaded_plan(g, &backend);
            assert!(plan.inputs[3].is_empty());
            let kernel = plan.prepare(backend.clone())?;
            for visible in [true, false, true] {
                let keep = u8::from(visible);
                let bias = if visible { 2f32 } else { f32::NEG_INFINITY };
                let mask = if dtype == fp {
                    std::ptr::from_ref(&bias).cast()
                } else {
                    std::ptr::from_ref(&keep).cast()
                };
                let result = stream_tests::run(
                    &plan,
                    kernel.as_ref(),
                    &[
                        (q.as_ptr().cast(), fp),
                        (k.as_ptr().cast(), fp),
                        (v.as_ptr().cast(), fp),
                        (mask, dtype),
                        (lengths.as_ptr().cast(), DataType::Int64),
                        (table.as_ptr().cast(), DataType::Int32),
                    ],
                )?;
                // Lane zero averages two pages. Lane one starts at page two.
                assert_eq!(result.len(), 12);
                for (lane, want) in result.chunks_exact(6).zip([4., 10.]) {
                    let expected = if visible { want } else { 0. };
                    assert!(
                        lane.iter().all(|&v| (v - expected).abs() < 1e-4),
                        "{dtype:?} {visible} {lane:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn expanded_bias_can_exceed_the_tensor_limit_when_only_the_row_is_bound() {
        // Over three billion logical scores. Only one FP32 bias row is live.
        let mut g = oversized_grid(4);
        let bias = g.create_value(DataType::Float32, static_shape([196608]));
        g.add_input(bias);
        let grid = expand_row(&mut g, bias, [2, 2, 4096, 196608]);
        let id = g.value(g.outputs()[0]).producer().unwrap();
        g.replace_input(id, 3, Some(grid));
        Fuse { subgroup: true }
            .run(&mut g, &PassContext::new())
            .unwrap();
        g.validate().unwrap();
        assert_eq!(g.num_nodes(), 1);
        let node = g.nodes().values().next().unwrap();
        let plan = Plan::resolve(&g, node).unwrap();
        assert_eq!(node.inputs()[3], Some(bias));
        assert_eq!(plan.inputs[3], [196608]);
        assert_eq!(plan.mask, Some([1, 1, 1, 196608]));
        assert_eq!(plan.geometry[11], 0);
    }

    #[test]
    fn fixed_bank_can_skip_an_oversized_score_row_set_only_with_subgroups() {
        // One query per head, 2 * 8192 * 196608 logical scores and no
        // lengths input. Each actual tensor fits the backend independently.
        for subgroup in [false, true] {
            let mut g = with_depth(1, 8192, 65536, 4);
            Fuse { subgroup }.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_nodes() == 1, subgroup);
        }
    }

    #[test]
    fn multi_row_without_lengths_remains_eligible_for_tiling() {
        let mut g = with_rows(4);
        let before = g.num_nodes();
        rewrite(&mut g);
        assert_eq!(g.num_nodes(), before);
    }

    #[test]
    fn preserve_observable_or_unproven_reads() {
        for case in 0..6 {
            let mut g = graph();
            let id = |op: &str| g.nodes().values().find(|n| n.op_type == op).unwrap().id();
            let (gather, reshape) = (id("Gather"), id("Reshape"));
            let dims = g.node(reshape).inputs()[1].unwrap();
            let rows = g.node(gather).outputs()[0].unwrap();
            match case {
                0 => g.add_output(rows),
                1 => g.add_input(dims),
                2 => g.set_initializer(dims, dimensions([2, 6, 1, 4])),
                3 => {
                    let other = g.create_value(DataType::Int32, static_shape([2, 3]));
                    g.add_input(other);
                    g.replace_input(gather, 1, Some(other));
                }
                4 => g.node_mut(gather).set_overload("other"),
                _ => {
                    let out = g.create_value(DataType::Float32, g.value(rows).shape().to_vec());
                    g.insert_node(Node::new(
                        NodeId(0),
                        "Identity",
                        vec![Some(rows)],
                        vec![out],
                    ));
                    g.add_output(out);
                }
            };
            let before = g.num_nodes();
            rewrite(&mut g);
            assert_eq!(g.num_nodes(), before, "case {case}");
        }
    }

    fn table(data: &[i32; 6]) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Int32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        )
    }

    #[test]
    fn validate_each_binding_and_only_copy_negative_indices() {
        let pages = Pages {
            count: 3,
            size: 2,
            columns: 3,
            mask_storage: MaskStorage::Bias,
            log_normalizer: false,
            bounds: None,
        };
        let indices = [0, 1, 2, 0, 0, 1];
        assert_eq!(
            pages.indices(&table(&indices)).unwrap().as_ptr(),
            indices.as_ptr()
        );
        assert_eq!(
            &*pages.indices(&table(&[-3, -2, -1, 0, 0, 1])).unwrap(),
            &indices
        );
        for bad in [-4, 3] {
            let err = pages.indices(&table(&[0, 1, 2, 0, 0, bad])).unwrap_err();
            assert!(err.to_string().contains("outside"));
        }
    }

    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn metal_rebinds_across_invalid_and_negative_tables() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
        let backend = Arc::new(Backend::load(&path)?);
        check_rebinding(backend.clone(), false, 1)?;
        check_rebinding(backend.clone(), true, 1)?;
        check_rebinding(backend, true, 4)
    }

    fn reloaded_plan(graph: Graph, backend: &Backend) -> Plan {
        let g = crate::drift::rewrite::reload(graph);
        let call = g.nodes().values().next().unwrap();
        let Some(crate::registry::GraphOp::Indexed(plan)) =
            crate::registry::GraphOp::resolve(&g, call, 1, || backend)
        else {
            panic!("reloaded indexed call must select the indexed kernel");
        };
        *plan
    }

    fn check_rebinding(backend: Arc<Backend>, external: bool, rows: usize) -> Result<()> {
        let mut g = with_rows(rows);
        if external {
            let id = g.value(g.outputs()[0]).producer().unwrap();
            let mut inputs = g.node(id).inputs().to_vec();
            inputs.resize(6, None);
            let lengths = g.create_value(DataType::Int64, static_shape([2]));
            g.add_input(lengths);
            inputs.push(Some(lengths));
            g.set_node_inputs(id, inputs);
        }
        rewrite(&mut g);
        let plan = reloaded_plan(g, &backend);
        let kernel = plan.prepare(backend)?;
        let q = vec![1_f32; 16 * rows];
        let n = rows as i64;
        let q_shape = [2, 2, rows, 4];
        let q_strides = [8 * n, 4 * n, 4, 1];
        let k = [1_f32; 24];
        let v: Vec<_> = (0..6).flat_map(|x| [x as f32, 1., -1.]).collect();
        let host = DeviceId::cpu();
        let run = |blocks: &[i32; 6], lengths: [i64; 2]| -> Result<Vec<f32>> {
            let mut out = vec![f32::NAN; 12 * rows];
            let mut inputs = vec![
                TensorView::new(
                    DevicePtr(q.as_ptr().cast()),
                    DataType::Float32,
                    &q_shape,
                    &q_strides,
                    host,
                ),
                TensorView::new(
                    DevicePtr(k.as_ptr().cast()),
                    DataType::Float32,
                    &[3, 2, 1, 4],
                    &[8, 4, 4, 1],
                    host,
                ),
                TensorView::new(
                    DevicePtr(v.as_ptr().cast()),
                    DataType::Float32,
                    &[3, 2, 1, 3],
                    &[6, 3, 3, 1],
                    host,
                ),
            ];
            if external {
                inputs.push(TensorView::new(
                    DevicePtr(lengths.as_ptr().cast()),
                    DataType::Int64,
                    &[2],
                    &[1],
                    host,
                ));
            }
            inputs.push(table(blocks));
            kernel.execute(
                &inputs,
                &mut [TensorMut::new(
                    DevicePtrMut(out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[2, 2, rows, 3],
                    &[6 * n, 3 * n, 3, 1],
                    host,
                )],
            )?;
            Ok(out)
        };
        assert!(run(&[0, 0, 0, 1, 2, 3], [6, 6]).is_err());
        if external {
            let blocks = [2, 0, 1, 1, 1, 1];
            for invalid in [-1, 7] {
                let err = run(&blocks, [2, invalid]).unwrap_err();
                assert!(err.to_string().contains("nonpad_kv_seqlen[1]"));
            }
            let out = run(&blocks, [3, 1])?;
            // First sequence sees values 4,5,0 and second sees only 2.
            for (i, c) in out.chunks_exact(3).enumerate() {
                assert!(
                    (c[0] - if i < 2 * rows { 3. } else { 2. }).abs() < 1e-5,
                    "{out:?}"
                );
            }
        }
        for (blocks, means) in [
            ([-3, 0, 0, -1, 2, -1], [0.5, 4.5]),
            ([2, 0, 1, 1, 1, 1], [2.5, 2.5]),
        ] {
            let out = run(&blocks, [6, 6])?;
            for (i, chunk) in out.chunks_exact(3).enumerate() {
                for (&x, y) in chunk.iter().zip([means[i / (2 * rows)], 1., -1.]) {
                    assert!((x - y).abs() < 1e-5, "{out:?}");
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod stream_tests;
