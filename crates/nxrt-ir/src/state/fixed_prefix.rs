//! Opt-in slicing of fixed causal attention reads, preserving full scatter outputs.

use super::{IndexedMode, recognize};
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef};

fn input(node: &Node, index: usize) -> Result<ValueId, String> {
    node.inputs().get(index).copied().flatten().ok_or_else(|| {
        format!(
            "logical attention prefix requires input {index} of {}",
            node.op_type
        )
    })
}

fn producer<'a>(graph: &'a Graph, value: ValueId, op_type: &str) -> Result<&'a Node, String> {
    graph
        .value(value)
        .producer()
        .and_then(|id| graph.try_node(id))
        .filter(|node| node.domain().is_empty() && node.op_type == op_type)
        .ok_or_else(|| format!("logical attention prefix expected {value:?} from {op_type}"))
}

fn i64_vector(graph: &mut Graph, values: &[i64]) -> ValueId {
    let value = graph.create_value(DataType::Int64, vec![Dim::Static(values.len())]);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        value,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![values.len()], bytes).into()),
    );
    value
}

fn append(graph: &mut Graph, op_type: &str, inputs: &[ValueId], output: ValueId) {
    graph.insert_node(Node::new(
        NodeId(0),
        op_type,
        inputs.iter().copied().map(Some).collect(),
        vec![output],
    ));
}

pub(super) fn scalar(graph: &Graph, id: ValueId, expected: i64) -> bool {
    matches!(graph.initializer(id), Some(WeightRef::Inline(t))
        if graph.is_constant_initializer(id) && t.dtype == DataType::Int64
        && t.dims.is_empty() && t.data.as_slice() == expected.to_le_bytes())
}

fn canonical_slots(graph: &Graph, slots: ValueId, capacity: usize) -> bool {
    if let Some(WeightRef::Inline(t)) = graph.initializer(slots) {
        return graph.is_constant_initializer(slots)
            && t.dtype == DataType::Int64
            && t.dims == [capacity]
            && t.data.len() == capacity.saturating_mul(8)
            && t.data
                .chunks_exact(8)
                .enumerate()
                .all(|(i, bytes)| bytes == (i as i64).to_le_bytes());
    }
    producer(graph, slots, "Range").is_ok_and(|range| {
        super::standard_output(range, slots)
            && range.attributes.is_empty()
            && range.inputs().len() == 3
            && [0, capacity as i64, 1]
                .into_iter()
                .enumerate()
                .all(|(i, x)| input(range, i).is_ok_and(|id| scalar(graph, id, x)))
    })
}

pub(super) fn position_rows(graph: &Graph, view: ValueId) -> Result<ValueId, String> {
    let expand = producer(graph, view, "Unsqueeze")?;
    if !super::standard_output(expand, view)
        || expand.inputs().len() != 2
        || !expand.attributes.is_empty()
    {
        return Err(format!(
            "expected a standard two-input Unsqueeze at {view:?} for row positions"
        ));
    }
    let axes = input(expand, 1)?;
    if !matches!(graph.initializer(axes), Some(WeightRef::Inline(t))
        if graph.is_constant_initializer(axes) && t.dtype == DataType::Int64
        && t.dims == [2] && t.data.len() == 16 && t.data[..8] == 1i64.to_le_bytes() && t.data[8..] == 3i64.to_le_bytes())
    {
        return Err(format!(
            "logical prefix expects position axes [1, 3] at {view:?}. Use the full mask for other broadcasts"
        ));
    }
    input(expand, 0)
}

fn first_position(graph: &Graph, start: ValueId) -> Result<ValueId, String> {
    let gather = producer(graph, start, "Gather")?;
    if !super::standard_output(gather, start)
        || gather.inputs().len() != 2
        || gather.attributes.len() != 1
        || !matches!(gather.attr("axis"), Some(Attribute::Int(1 | -1)))
        || !scalar(graph, input(gather, 1)?, 0)
    {
        return Err(format!(
            "fixed prefix start {start:?} must gather position zero along the token axis"
        ));
    }
    input(gather, 0)
}

fn writes_positions(graph: &Graph, scatter: &Node, positions: ValueId) -> Result<bool, String> {
    match scatter.op_type.as_str() {
        "ScatterElements" if recognize::assigns_rows(scatter) => {
            let indices = producer(graph, input(scatter, 1)?, "Expand")?;
            Ok(position_rows(graph, input(indices, 0)?)? == positions)
        }
        "TensorScatter" if IndexedMode::tensor_scatter(scatter) == Some(IndexedMode::Linear) => {
            Ok(first_position(graph, input(scatter, 2)?)? == positions)
        }
        _ => Ok(false),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Prefix {
    Lengths(ValueId),
    Mask(ValueId),
}

impl Prefix {
    fn positions(self, graph: &Graph, capacity: usize) -> Result<ValueId, String> {
        match self {
            Self::Lengths(end) => {
                // The end of a linear write is start + U. Bind both operands
                // to the same position tensor before using this as a slice end.
                let sum = producer(graph, end, "Add")?;
                let positions = first_position(graph, input(sum, 0)?)?;
                let count = input(sum, 1)?;
                let shape = producer(graph, count, "Shape")?;
                if !super::standard_output(sum, end)
                    || !sum.attributes.is_empty()
                    || sum.inputs().len() != 2
                    || !super::standard_output(shape, count)
                    || shape.inputs() != [Some(positions)]
                    || shape.attributes.len() != 2
                    || shape.attr("start").and_then(Attribute::as_int) != Some(1)
                    || shape.attr("end").and_then(Attribute::as_int) != Some(2)
                    || graph.value(end).tensor_dtype() != Some(DataType::Int64)
                    || !matches!(
                        graph.value(end).tensor_shape().map(Vec::as_slice),
                        Some([Dim::Static(1)])
                    )
                {
                    return Err(format!(
                        "logical prefix requires INT64 [1] lengths {end:?} from the first position plus the position count. Use full-capacity reads for other controls"
                    ));
                }
                Ok(positions)
            }
            Self::Mask(mask) => {
                let causal = producer(graph, mask, "LessOrEqual")?;
                if !super::standard_output(causal, mask)
                    || causal.inputs().len() != 2
                    || !causal.attributes.is_empty()
                    || !canonical_slots(graph, input(causal, 0)?, capacity)
                    || graph.value(mask).tensor_dtype() != Some(DataType::Bool)
                    || graph
                        .value(mask)
                        .tensor_shape()
                        .is_none_or(|s| s.len() != 4)
                {
                    return Err(format!(
                        "logical prefix requires a rank-four causal mask over slots [0, {capacity}) at {mask:?}. Use full reads for other slot orders"
                    ));
                }
                position_rows(graph, input(causal, 1)?)
            }
        }
    }
}

// A causal exclusion can move into Attention only if the other factor
// remains an equivalent score operand by itself. In particular a final
// axis of one broadcasts in And/Where but may be a short Attention mask.
fn check_operand(graph: &Graph, id: NodeId, mask: ValueId, capacity: usize) -> Result<(), String> {
    let value = graph.value(mask);
    if !matches!(
        value.tensor_dtype(),
        Some(DataType::Bool | DataType::Float32)
    ) || !value.tensor_shape().is_some_and(|shape| {
        shape.is_empty() || (shape.len() <= 4 && shape.last() == Some(&Dim::Static(capacity)))
    }) {
        return Err(format!(
            "fixed Attention {id:?} needs a Boolean mask or FP32 bias, scalar or with one to four axes ending in capacity {capacity} at {mask:?}. Use full reads for other broadcasts"
        ));
    }
    Ok(())
}

// What still has to be applied after Attention takes over causality.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Residual {
    Input(ValueId),
    MaskedBias {
        keep: ValueId,
        bias: ValueId,
        hidden: ValueId,
    },
}

impl Residual {
    fn operands(self) -> impl Iterator<Item = ValueId> {
        let (first, second) = match self {
            Self::Input(value) => (value, None),
            Self::MaskedBias { keep, bias, .. } => (keep, Some(bias)),
        };
        std::iter::once(first).chain(second)
    }
}

// Infer the residual Where independently of the causal grid. In particular
// its query axis can be one even when the original mask has U rows.
fn broadcast_shape(a: &[Dim], b: &[Dim]) -> Option<Vec<Dim>> {
    let mut shape = super::kv_mask_axes(a, Dim::Static(1))?;
    for (out, dim) in shape
        .iter_mut()
        .zip(super::kv_mask_axes(b, Dim::Static(1))?)
    {
        if *out == Dim::Static(1) {
            *out = dim;
        } else if dim != Dim::Static(1) && dim != *out {
            return None;
        }
    }
    Some(shape[4 - a.len().max(b.len())..].to_vec())
}

// Only remove bypassed nodes after all readers have been checked and rewired.
#[derive(Default)]
struct Compositions {
    selections: std::collections::BTreeSet<ValueId>,
    intersections: std::collections::BTreeSet<ValueId>,
}

impl Compositions {
    fn factors(
        &mut self,
        graph: &Graph,
        mask: ValueId,
    ) -> Result<(ValueId, Option<Residual>), String> {
        let mut keep = mask;
        let mut additive = None;
        if graph.value(mask).tensor_dtype() == Some(DataType::Float32) {
            let Some((visible, bias)) = super::projection::restricted(graph, mask)
                .filter(|&(_, b)| graph.value(b).tensor_dtype() == Some(DataType::Float32))
            else {
                return Err(format!(
                    "fixed Attention bias {mask:?} must use Where(visibility, bias, -infinity) with an immutable FP32 scalar exclusion. Keep full reads for finite or dynamic fills"
                ));
            };
            self.selections.insert(mask);
            if !super::projection::is_zero(graph, bias) {
                additive = Some(bias);
            }
            keep = visible;
        }
        if let Some((comparison, operand)) = intersection(graph, keep) {
            self.intersections.insert(keep);
            let residual = match additive {
                Some(bias) => Residual::MaskedBias {
                    keep: operand,
                    bias,
                    hidden: input(producer(graph, mask, "Where")?, 2)?,
                },
                None => Residual::Input(operand),
            };
            return Ok((comparison, Some(residual)));
        }
        Ok((keep, additive.map(Residual::Input)))
    }
}

fn intersection(graph: &Graph, mask: ValueId) -> Option<(ValueId, ValueId)> {
    let and = graph.node(graph.value(mask).producer()?);
    if and.op_type != "And" {
        return None;
    }
    let [Some(a), Some(b)] = and.inputs() else {
        return None;
    };
    if !super::standard_output(and, mask)
        || !and.attributes.is_empty()
        || graph.value(mask).tensor_dtype() != Some(DataType::Bool)
    {
        return None;
    }
    [(*a, *b), (*b, *a)].into_iter().find(|&(keep, operand)| {
        graph.value(operand).tensor_dtype() == Some(DataType::Bool)
            && producer(graph, keep, "LessOrEqual")
                .and_then(|cmp| input(cmp, 1))
                .and_then(|rhs| position_rows(graph, rhs))
                .is_ok()
    })
}

// Under the contiguous-write contract, row i of a U-row query sees
// slots through end - U + i. The equivalence needs one position per
// query. Broadcasting one position over many queries is different, as
// is shifting the anchor of a pre-existing Attention window.
fn can_use_lengths(
    graph: &Graph,
    node: &Node,
    positions: ValueId,
    residual: Option<Residual>,
) -> bool {
    if let Some(Residual::MaskedBias { keep, bias, .. }) = residual
        && broadcast_shape(graph.value(keep).shape(), graph.value(bias).shape()).is_none()
    {
        return false;
    }
    graph.effective_opset(node).is_some_and(|v| v >= 24)
        && node.attr("left_window_size").is_none()
        && node.attr("right_window_size").is_none()
        && matches!(
            (node.inputs()[0].and_then(|q| graph.value(q).tensor_shape()).map(Vec::as_slice),
             graph.value(positions).tensor_shape().map(Vec::as_slice)),
            (Some([Dim::Static(1), _, queries, _]), Some([Dim::Static(1), tokens]))
                if queries == tokens && residual.into_iter().flat_map(Residual::operands).all(|operand| {
                    // Do not erase a runtime broadcast check between an
                    // independent row dimension and the causal comparison.
                    !matches!(graph.value(operand).shape(), [.., rows, _]
                        if *rows != Dim::Static(1) && rows != tokens)
                })
        )
}

// A tensor graph with an explicit causal mask can also use bounded reads.
fn mask_end(graph: &mut Graph, positions: ValueId, zero: ValueId) -> ValueId {
    let shape_param = i64_vector(graph, &[-1]);
    let sentinel = i64_vector(graph, &[-1]);
    let one = i64_vector(graph, &[1]);
    let flat_len = Dim::Symbolic(graph.create_symbol(None));
    let flat = graph.create_value(DataType::Int64, vec![flat_len]);
    append(graph, "Reshape", &[positions, shape_param], flat);
    // The sentinel gives empty position tensors an exclusive end of zero.
    let sentinel_len = Dim::Symbolic(graph.create_symbol(None));
    let with_sentinel = graph.create_value(DataType::Int64, vec![sentinel_len]);
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(flat), Some(sentinel)],
        vec![with_sentinel],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    let max = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "ReduceMax", &[with_sentinel, zero], max);
    let end = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "Add", &[max, one], end);
    end
}

/// Restrict fixed K/V reads and their score operands to the last written
/// position. The caller supplies one sequence with consecutive, increasing
/// nonnegative absolute write positions inside the bank, in query order.
/// Visibility holes never shorten the written prefix. Storage and observable
/// presents retain their full capacity. Verify all readers before mutation.
pub fn lower_fixed_attention_prefix(graph: &mut Graph, capacity: usize) -> Result<(), String> {
    if capacity == 0 || i64::try_from(capacity).is_err() {
        return Err(format!(
            "invalid attention capacity {capacity}. Supply a positive INT64 slot count"
        ));
    }
    let attention = graph
        .nodes()
        .values()
        .filter(|node| node.domain().is_empty() && node.op_type == "Attention")
        .map(|node| node.id())
        .collect::<Vec<_>>();
    if attention.is_empty() {
        return Err("logical prefix requires fixed causal Attention".into());
    }
    // Lexical consumers have no positional edge. They still observe the
    // original capacity of both the mask and any storage conversion.
    let captured: std::collections::HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let private_to = |graph: &Graph, id, readers| {
        !graph.value(id).is_graph_output()
            && !captured.contains(&id)
            && graph.num_uses(id) == readers
    };
    enum Scores {
        Operand,
        Implicit(Option<Residual>),
        Comparison,
    }
    let mut verified = Vec::new();
    let mut controls = std::collections::BTreeMap::new();
    let mut compositions = Compositions::default();
    let mut shared = None;
    let mut length = None;
    for id in attention {
        let node = graph.node(id);
        let (prefix, residual) = match (node.inputs(), node.attr("is_causal")) {
            (
                [Some(_), Some(_), Some(_), operand, None, None, Some(end)],
                Some(Attribute::Int(1)),
            ) => {
                if let Some(mask) = operand {
                    check_operand(graph, id, *mask, capacity)?;
                }
                (Prefix::Lengths(*end), None)
            }
            ([Some(_), Some(_), Some(_), Some(mask)], None | Some(Attribute::Int(0))) => {
                let (comparison, operand) = compositions.factors(graph, *mask)?;
                for value in operand.into_iter().flat_map(Residual::operands) {
                    check_operand(graph, id, value, capacity)?;
                }
                (Prefix::Mask(comparison), operand)
            }
            _ => {
                return Err(format!(
                    "logical prefix requires fixed Attention with causal lengths or an explicit causal mask at {id:?}"
                ));
            }
        };
        if !matches!(node.outputs(), [Some(out)] if super::standard_output(node, *out)) {
            return Err(format!(
                "logical prefix requires one standard Attention context at {id:?}. Keep full reads for additional outputs"
            ));
        }
        // The identity that matters is the write sequence. Different
        // layers can build their own comparisons or compute its length.
        let (positions, readers) = match controls.entry(prefix) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let source = prefix.positions(graph, capacity)?;
                let previous = *shared.get_or_insert(source);
                if previous != source {
                    return Err(format!(
                        "fixed Attention {id:?} derives its prefix from {source:?}, expected {previous:?}. Use the same position tensor for all fixed reads and writes"
                    ));
                }
                e.insert((source, 0))
            }
        };
        let positions = *positions;
        let verify_read = |slot| {
            let output = input(node, slot)?;
            let cast = producer(graph, output, "Cast").ok();
            let present = match cast {
                Some(cast) => input(cast, 0)?,
                None => output,
            };
            let scatter = graph
                .value(present)
                .producer()
                .and_then(|id| graph.try_node(id))
                .ok_or_else(|| {
                    format!("fixed attention {id:?} input {slot} requires a scatter producer")
                })?;
            if !super::standard_output(scatter, present)
                || !writes_positions(graph, scatter, positions)?
                || !matches!(graph.value(present).tensor_shape().map(Vec::as_slice), Some([Dim::Static(1), _, Dim::Static(n), _]) if *n == capacity)
                || graph.value(output).tensor_dtype() != Some(DataType::Float32)
                || graph.value(output).tensor_shape() != graph.value(present).tensor_shape()
                || cast.is_some_and(|n| {
                    !super::standard_output(n, output) || !private_to(graph, output, 1)
                })
            {
                return Err(format!(
                    "logical prefix requires fixed BNSH K/V, exclusive casts and shared linear write positions at {id:?} input {slot}"
                ));
            }
            Ok((cast.map(Node::id), present, output))
        };
        let scores = match prefix {
            Prefix::Lengths(end) => {
                length.get_or_insert(end);
                Scores::Operand
            }
            Prefix::Mask(_) if can_use_lengths(graph, node, positions, residual) => {
                Scores::Implicit(residual)
            }
            Prefix::Mask(mask) if node.inputs()[3] == Some(mask) => {
                *readers += 1;
                Scores::Comparison
            }
            // Preserve the complete composition for independent query anchors.
            Prefix::Mask(_) => Scores::Operand,
        };
        verified.push((id, verify_read(1)?, verify_read(2)?, scores));
    }
    let positions = shared.ok_or("logical prefix has no shared control")?;
    if graph.value(positions).tensor_dtype() != Some(DataType::Int64)
        || !matches!(
            graph.value(positions).tensor_shape().map(Vec::as_slice),
            Some([Dim::Static(1), _])
        )
    {
        return Err("logical prefix requires INT64 positions shaped [1, tokens]".into());
    }
    let zero = i64_vector(graph, &[0]);
    let kv_axis = i64_vector(graph, &[2]);
    let end = length.unwrap_or_else(|| mask_end(graph, positions, zero));
    let active = Dim::Symbolic(graph.create_symbol(None));
    // Multiple readers of one version share the same projections, even
    // when their windows and score operands differ.
    let mut slices = std::collections::HashMap::new();
    let mut score_axis = None;
    enum Axis {
        Sequence,
        Score,
    }
    let mut slice = |graph: &mut Graph, value, kind| {
        let (axis, axis_value) = match kind {
            Axis::Sequence => (2, kv_axis),
            Axis::Score => {
                let Some(axis) = graph.value(value).shape().len().checked_sub(1) else {
                    return value;
                };
                (
                    axis,
                    *score_axis.get_or_insert_with(|| i64_vector(graph, &[-1])),
                )
            }
        };
        *slices.entry((value, axis)).or_insert_with(|| {
            let input = graph.value(value);
            let mut shape = input.shape().to_vec();
            shape[axis] = active;
            let output = graph.create_value(input.dtype(), shape);
            append(graph, "Slice", &[value, zero, end, axis_value], output);
            output
        })
    };
    // Separate implicit causality first. Remove unused selections
    // before intersections, since a selection may consume an intersection.
    // Graph outputs, captures and all ordinary consumers keep their shapes.
    let mut masked = std::collections::HashMap::new();
    for &(id, _, _, ref scores) in &verified {
        if let Scores::Implicit(operand) = scores {
            let reduced = operand.map(|score| match score {
                Residual::Input(value) => slice(graph, value, Axis::Score),
                Residual::MaskedBias { keep, bias, hidden } => {
                    *masked.entry(score).or_insert_with(|| {
                        let keep = slice(graph, keep, Axis::Score);
                        let bias = slice(graph, bias, Axis::Score);
                        let shape =
                            broadcast_shape(graph.value(keep).shape(), graph.value(bias).shape())
                                .expect("verified residual broadcast");
                        let output = graph.create_value(DataType::Float32, shape);
                        append(graph, "Where", &[keep, bias, hidden], output);
                        output
                    })
                }
            });
            graph.replace_input(id, 3, reduced);
        }
    }
    for output in compositions
        .selections
        .into_iter()
        .chain(compositions.intersections)
    {
        if private_to(graph, output, 0) {
            graph.remove_node(
                graph
                    .value(output)
                    .producer()
                    .expect("verified score composition"),
            );
        }
    }
    // Share one bounded comparison among the remaining direct readers.
    let private: Vec<_> = controls
        .into_iter()
        .filter_map(|(control, (_, readers))| match control {
            Prefix::Mask(mask) if private_to(graph, mask, readers) => Some(mask),
            _ => None,
        })
        .collect();
    for (id, key, value, scores) in verified {
        let mut node = graph.node(id).clone();
        if matches!(scores, Scores::Implicit(_)) {
            node.attributes
                .insert("is_causal".into(), Attribute::Int(1));
            node.extend_inputs([None, None, Some(end)]);
        } else if matches!(scores, Scores::Comparison)
            && let Some(&mask) = private.first()
        {
            node.set_input(3, Some(mask));
        } else if let Some(operand) = node.inputs()[3] {
            node.set_input(3, Some(slice(graph, operand, Axis::Score)));
        }
        for (slot, (cast, present, output)) in [(1, key), (2, value)] {
            let sliced = slice(graph, present, Axis::Sequence);
            let Some(cast) = cast else {
                node.set_input(slot, Some(sliced));
                continue;
            };
            let mut cast_node = graph.node(cast).clone();
            cast_node.set_input(0, Some(sliced));
            let shape = graph.value(sliced).shape().to_vec();
            graph
                .value_mut(output)
                .set_tensor_facts(DataType::Float32, shape);
            graph.replace_node(cast, cast_node);
        }
        graph.replace_node(id, node);
    }
    for mask in private {
        let comparison = graph.value(mask).producer().expect("verified causal mask");
        if graph.has_uses(mask) {
            // Older schemas and unaligned queries still need explicit
            // scores. Limit the slot vector before comparing it to rows.
            let slots = graph.node(comparison).inputs()[0].expect("verified slots");
            let columns = graph.create_value(DataType::Int64, vec![active]);
            append(graph, "Slice", &[slots, zero, end, zero], columns);
            graph.replace_input(comparison, 0, Some(columns));
            let mut shape = graph.value(mask).shape().to_vec();
            shape[3] = active;
            graph
                .value_mut(mask)
                .set_tensor_facts(DataType::Bool, shape);
        } else {
            // Several comparisons may share a Range or Unsqueeze. Only
            // retire the producer when its last consumer has gone away.
            let sources = graph.node(comparison).inputs().to_vec();
            graph.remove_node(comparison);
            for source in sources.into_iter().flatten() {
                let value = graph.value(source);
                if !graph.has_uses(source)
                    && !value.is_graph_output()
                    && !captured.contains(&source)
                    && let Some(producer) = value.producer()
                {
                    graph.remove_node(producer);
                }
            }
        }
    }
    Ok(())
}
