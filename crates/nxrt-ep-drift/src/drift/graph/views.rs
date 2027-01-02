//! Logical tensors, static views and index transformations.
use super::*;
pub(in crate::drift) fn logical_shape(graph: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let value = graph.value(id);
    value
        .tensor_shape()
        .and_then(|shape| as_static_shape(shape))
        .ok_or_else(|| {
            let producer = value.producer().map(|id| (id, graph.node(id).op_type.as_str()));
            invalid(format!(
                "whole-graph value {id:?} {:?} with shape {:?} from {producer:?} needs concrete extents before compilation; shape dependencies{}",
                value.name, value.tensor_shape(), shape_dependencies(graph, id)
            ))
        })
}

pub(super) fn retained_axes(shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| (shape.len() <= 4 || extent != 1).then_some(axis))
        .collect()
}

pub(super) fn wire_shape(shape: &[usize]) -> Option<[i32; 4]> {
    if shape.len() <= 4 {
        return crate::bhwc(shape);
    }
    let mut compact: Vec<_> = shape
        .iter()
        .copied()
        .filter(|&extent| extent != 1)
        .collect();
    while compact.len() > 4 {
        let leading = compact.remove(0);
        compact[0] = leading.checked_mul(compact[0])?;
    }
    crate::bhwc(&compact)
}

pub(super) fn aligned_wire(shape: &[usize], output: &[usize]) -> Option<[i32; 4]> {
    let leading = output.len().checked_sub(shape.len())?;
    let kept: Vec<_> = retained_axes(output)
        .into_iter()
        .map(|axis| axis.checked_sub(leading).map_or(1, |axis| shape[axis]))
        .collect();
    crate::bhwc(&kept)
}

// Import dense OIHW taps through a flat word port. A normal
// BHWC port pads every three-column row and prevents a mapped binding.
pub(super) fn dense_filter_port(graph: &Graph, id: ValueId) -> Option<Tensor> {
    let [(consumer, 1)] = graph.uses(id)[..] else {
        return None;
    };
    let node = graph.node(consumer);
    // Private half filters keep two elements per word after replay.
    // Only FP32 uses a full word for every OIHW element.
    if !float_conv_consumer(graph, node)
        || graph.outputs().contains(&id)
        || node.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
    {
        return None;
    }
    let shape = logical_shape(graph, id).ok()?;
    let [oc, ic, _, 3] = shape[..] else {
        return None;
    };
    if oc < 8 || ic < 8 || !ic.is_multiple_of(4) {
        return None;
    }
    let n = i32::try_from(nxrt_ir::checked_numel(&shape)?).ok()?;
    // The shader reads individual FP32 words. A raw word port permits
    // four-byte-aligned Metal offsets without a float4 alignment copy.
    Tensor::new([1, 1, 1, n], Scalar::I32).ok()
}

// A matrix product consumes one contiguous filter row per leading channel.
// Collapse the other axes before packing, so short tap axes do not each
// require a padded slice. Keep direct shaders on their original layout.
pub(super) fn conv_matrix_port(graph: &Graph, id: ValueId) -> Option<Tensor> {
    let [(consumer, 1)] = graph.uses(id)[..] else {
        return None;
    };
    let node = graph.node(consumer);
    if !is_graph_conv_or_transpose(graph, node) || graph.outputs().contains(&id) {
        return None;
    }
    let shape = logical_shape(graph, id).ok()?;
    let (&rows, tail) = shape.split_first()?;
    let columns = nxrt_ir::checked_numel(tail)?;
    if columns == *tail.last()? {
        return None;
    }
    let input = logical_shape(graph, node.inputs()[0]?).ok()?;
    let batch = *input.first()?;
    if node.op_type == "ConvTranspose" {
        // Batched 1D and all 2D transposes use patch matrices. Single-image
        // 1D has a bounded intermediate and may instead read individual taps.
        if let [1, _, width] = input.as_slice()
            && !transpose_columns_fit(columns, *width)
        {
            return None;
        }
    } else {
        let all = |name: &str, value| {
            node.attr(name)
                .and_then(|a| a.as_ints())
                .is_none_or(|v| v.iter().all(|&n| n == value))
        };
        if batch != 1
            || !all("pads", 0)
            || node.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
        {
            return None;
        }
        if shape.len() == 3 {
            if columns > MAX_IM2COL_WIDTH && (tail[1] != 1 || !all("strides", 1)) {
                return None;
            }
        } else if !tail[1..].iter().all(|&d| d == 1) || !all("strides", 1) {
            return None;
        }
    }
    Tensor::new(crate::bhwc(&[rows, columns])?, Scalar::F32).ok()
}

pub(in crate::drift) fn tensor(graph: &Graph, id: ValueId) -> Result<Tensor> {
    let shape = logical_shape(graph, id)?;
    match graph.value(id).dtype() {
        DataType::Float32 => {
            let shape = wire_shape(&shape).ok_or_else(|| {
                invalid(format!(
                    "whole-graph value {id:?} {:?} shape {shape:?} exceeds positive BHWC limits",
                    graph.value(id).name
                ))
            })?;
            Tensor::new(shape, Scalar::F32)
        }
        DataType::Bool => {
            let shape = wire_shape(&shape)
                .ok_or_else(|| invalid(format!("BOOL value {id:?} exceeds BHWC limits")))?;
            Tensor::new(shape, Scalar::I32)
        }
        DataType::Int64 if cfg!(target_endian = "little") => {
            let mut wire = crate::bhwc(&shape)
                .ok_or_else(|| invalid(format!("INT64 value {id:?} exceeds BHWC limits")))?;
            wire[3] = wire[3].checked_mul(2).ok_or_else(|| {
                invalid(format!("INT64 value {id:?} exceeds paired word capacity"))
            })?;
            Tensor::new(wire, Scalar::I32)
        }
        DataType::BFloat16 | DataType::Float16 if cfg!(target_endian = "little") => {
            let words = nxrt_ir::checked_numel(&shape)
                .map(|elements| elements.div_ceil(2))
                .and_then(|words| crate::bhwc(&[words]))
                .ok_or_else(|| {
                    invalid(format!(
                        "half-weight value {id:?} exceeds packed GPU word capacity"
                    ))
                })?;
            Tensor::new(words, Scalar::I32)
        }
        DataType::Float8E4M3FN if cfg!(target_endian = "little") => {
            let words = nxrt_ir::checked_numel(&shape)
                .filter(|&elements| elements % 4 == 0)
                .map(|elements| elements / 4)
                .and_then(|words| crate::bhwc(&[words]))
                .ok_or_else(|| {
                    invalid(format!(
                        "FP8 value {id:?} requires 4-byte word-aligned GPU storage"
                    ))
                })?;
            Tensor::new(words, Scalar::I32)
        }
        DataType::Uint32 if cfg!(target_endian = "little") => {
            let words = nxrt_ir::checked_numel(&shape)
                .and_then(|n| crate::bhwc(&[n]))
                .ok_or_else(|| invalid(format!("UINT32 value {id:?} exceeds GPU word capacity")))?;
            Tensor::new(words, Scalar::I32)
        }
        DataType::Uint8
            if cfg!(target_endian = "little")
                && matches!(shape.as_slice(), [bytes] if bytes % 4 == 0) =>
        {
            let words = crate::bhwc(&[shape[0] / 4])
                .ok_or_else(|| invalid(format!("packed value {id:?} exceeds GPU word capacity")))?;
            Tensor::new(words, Scalar::I32)
        }
        dtype => Err(invalid(format!(
            "whole-graph value {id:?} shape {shape:?} has unsupported {dtype:?} storage"
        ))),
    }
}

pub(super) fn unsupported(node: &Node, detail: impl std::fmt::Display) -> nxrt_ep_api::EpError {
    invalid(format!(
        "whole-graph node {:?} ({}::{}) cannot lower: {detail}",
        node.id(),
        node.domain(),
        node.op_type
    ))
}

pub(super) fn is_static_view(node: &Node) -> bool {
    node.is_default_domain()
        && matches!(
            node.op_type.as_str(),
            "Slice"
                | "Reshape"
                | "Identity"
                | "Flatten"
                | "Squeeze"
                | "Unsqueeze"
                | "Expand"
                | "Tile"
                | "Gather"
                | "GatherND"
                | "Pad"
        )
}

// Match the scalar-index, aligned overwrite path before eliding a private
// Cast. The scatter shader then narrows only the replacement rows.
pub(super) fn packed_scatter_casts(
    graph: &Graph,
    aliased_outputs: &[bool],
) -> HashMap<ValueId, ValueId> {
    graph
        .nodes()
        .values()
        .filter_map(|node| {
            let opset = graph.effective_opset(node)?;
            if node.has_runtime_artifact() || !node.overload.is_empty() {
                return None;
            }
            let is_tensor_scatter = crate::scatter::is_tensor_scatter(node, opset);
            let is_elements = crate::scatter::is_scatter_elements(node, opset)
                && matches!(
                    nxrt_ir::scatter::ScatterReduction::parse(node, opset).ok()?,
                    nxrt_ir::scatter::ScatterReduction::None
                );
            if !is_tensor_scatter && !is_elements {
                return None;
            }
            let [Some(output)] = node.outputs() else {
                return None;
            };
            let (data, updates, update_slot, indices_opt) = if is_tensor_scatter {
                match node.inputs() {
                    [Some(data), Some(updates)] => (*data, *updates, 1u32, None),
                    [Some(data), Some(updates), opt_idx] => (*data, *updates, 1u32, *opt_idx),
                    _ => return None,
                }
            } else {
                let [Some(data), Some(indices), Some(updates)] = node.inputs() else {
                    return None;
                };
                (*data, *updates, 2u32, Some(*indices))
            };
            let narrow_dtype = graph.value(data).dtype();
            let align = match narrow_dtype {
                DataType::Float16 => 8,
                DataType::Float8E4M3FN => 16,
                _ => return None,
            };
            if [data, updates, *output]
                .into_iter()
                .any(|id| graph.value(id).dtype() != narrow_dtype)
                || graph.outputs().contains(&updates)
                || graph.uses(updates).as_slice() != [(node.id(), update_slot)]
            {
                return None;
            }
            let cast = graph.node(graph.value(updates).producer()?);
            let ([Some(source)], [Some(target)]) = (cast.inputs(), cast.outputs()) else {
                return None;
            };
            if *target != updates
                || graph.value(*source).dtype() != DataType::Float32
                || cast.has_runtime_artifact()
                || !cast.overload.is_empty()
                || crate::cast::cast_target(cast, graph.effective_opset(cast)?)
                    != Some(narrow_dtype)
                || (narrow_dtype == DataType::Float8E4M3FN
                    && cast.attr("saturate").and_then(|v| v.as_int()).unwrap_or(1) == 0)
            {
                return None;
            }
            let data_shape = logical_shape(graph, data).ok()?;
            let update_shape = logical_shape(graph, updates).ok()?;
            let axis = if is_tensor_scatter {
                crate::scatter::tensor_scatter_axis_mode(node, data_shape.len())?.0
            } else {
                crate::scatter::elements_axis(node, data_shape.len())?
            };
            let is_aliased = graph
                .outputs()
                .iter()
                .position(|&id| id == *output)
                .is_some_and(|slot| aliased_outputs.get(slot).copied().unwrap_or(false));
            let upd_rows = *update_shape.get(axis)?;
            let inner_elems = nxrt_ir::checked_numel(&data_shape[axis + 1..])?;
            if axis + 1 >= data_shape.len()
                || data_shape.len() != update_shape.len()
                || upd_rows == 0
                || upd_rows > data_shape[axis]
                || data_shape
                    .iter()
                    .zip(&update_shape)
                    .enumerate()
                    .any(|(i, (a, b))| i != axis && a != b)
                || update_shape != logical_shape(graph, *source).ok()?
                || data_shape != logical_shape(graph, *output).ok()?
            {
                return None;
            }
            if is_tensor_scatter {
                let idx_ok = indices_opt.is_none_or(|idx| {
                    graph.value(idx).dtype() == DataType::Int64
                        && logical_shape(graph, idx).ok().as_deref() == Some(&[data_shape[0]][..])
                });
                return (inner_elems.is_multiple_of(align) && idx_ok).then_some((updates, *source));
            }
            let indices = indices_opt?;
            if !data_shape
                .last()
                .is_some_and(|&n| n > 0 && n.is_multiple_of(align))
                || (!is_aliased && upd_rows != 1)
                || update_shape != logical_shape(graph, indices).ok()?
            {
                return None;
            }
            let expand = graph.node(graph.value(indices).producer()?);
            let (index_source, _, _) =
                scatter_index_expand(graph, expand, graph.effective_opset(expand)?)?;
            let index_shape = logical_shape(graph, index_source).ok()?;
            let index_ok = shared_scatter_rows(&index_shape, &update_shape, axis);
            index_ok.then_some((updates, *source))
        })
        .collect()
}

// A compact position varies only along the update axis. Element count
// alone cannot distinguish a row vector from per-head or per-batch indices.
pub(super) fn shared_scatter_rows(indices: &[usize], updates: &[usize], axis: usize) -> bool {
    axis < updates.len()
        && indices.len() == updates.len()
        && indices
            .iter()
            .enumerate()
            .all(|(i, &n)| n == if i == axis { updates[axis] } else { 1 })
}

// Scatter can address an immutable broadcast index view directly. Skip
// materializing Expand only when every consumer uses it in the indices slot.
pub(super) fn scatter_index_expand(
    graph: &Graph,
    node: &Node,
    opset: u64,
) -> Option<(ValueId, ValueId, bool)> {
    if !crate::repeat::is_expand(node, opset)
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return None;
    }
    let ([Some(input), Some(_)], [Some(expanded)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if graph.value(*input).dtype() != DataType::Int64
        || graph.value(*expanded).dtype() != DataType::Int64
    {
        return None;
    }
    let shape = logical_shape(graph, *input).ok()?;
    let output = logical_shape(graph, *expanded).ok()?;
    let target = constant_i64(graph, node, 1)
        .ok()?
        .into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .ok()?;
    if shape.len() != output.len()
        || shape == output
        || nxrt_ir::broadcast_shapes(&shape, &target).ok()? != output
    {
        return None;
    }
    let consumers = graph.consumers(*expanded);
    let scatter_consumers = consumers
        .iter()
        .filter(|&&id| reads_scatter_index(graph, graph.node(id), *expanded))
        .count();
    let elide = !graph.outputs().contains(expanded) && scatter_consumers == consumers.len();
    (scatter_consumers != 0).then_some((*input, *expanded, elide))
}

// One row per batch, with no expansion of the index across feature columns.
pub(super) fn graph_batched_rows(graph: &Graph, node: &Node, version: u64) -> bool {
    if crate::gather::GatherNd::batch_dims(node, version) != Some(1) {
        return false;
    }
    let ([Some(x), Some(i)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let (x, i, y) = (graph.value(*x), graph.value(*i), graph.value(*y));
    let (Some(data), Some(indices), Some(output)) =
        (x.tensor_shape(), i.tensor_shape(), y.tensor_shape())
    else {
        return false;
    };
    x.dtype() == DataType::Float32
        && i.dtype() == DataType::Int64
        && y.dtype() == x.dtype()
        && matches!(data.as_slice(), [batch, _, width]
            if indices.as_slice() == [*batch, nxrt_ir::Dim::Static(1)] && output.as_slice() == [*batch, *width])
}

// A depth-one ScatterND selects whole rows. The checked ScatterElements
// shader can broadcast a single index across each row without an Expand.
pub(super) fn graph_indexed_scatter(graph: &Graph, node: &Node, version: u64) -> bool {
    if crate::scatter::is_scatter_elements(node, version) {
        return true;
    }
    let [Some(data), Some(indices), Some(updates)] = node.inputs() else {
        return false;
    };
    if !crate::scatter::is_indexed_scatter(node, version)
        || graph.value(*data).dtype() != DataType::Float32
        || graph.value(*updates).dtype() != DataType::Float32
        || graph.value(*indices).dtype() != DataType::Int64
        || !matches!(
            nxrt_ir::scatter::ScatterReduction::parse(node, version),
            Ok(nxrt_ir::scatter::ScatterReduction::None
                | nxrt_ir::scatter::ScatterReduction::Add
                | nxrt_ir::scatter::ScatterReduction::Mul)
        )
        || node.attributes.keys().any(|k| k != "reduction")
    {
        return false;
    }
    let (Some(source), Some(index), Some(values)) = (
        graph.value(*data).tensor_shape(),
        graph.value(*indices).tensor_shape(),
        graph.value(*updates).tensor_shape(),
    ) else {
        return false;
    };
    (1..=4).contains(&source.len())
        && index.len() == 2
        && index[1].as_static() == Some(1)
        && values.len() == source.len()
}

pub(super) fn reads_scatter_index(graph: &Graph, node: &Node, expanded: ValueId) -> bool {
    crate::scatter::is_scatter_elements(node, graph.effective_opset(node).unwrap_or(0))
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && matches!(node.inputs(), [Some(data), Some(indices), Some(updates)]
            if *indices == expanded && *data != expanded && *updates != expanded)
}

// Use the same groups of four channel slices as the native 32-thread reduction.
pub(super) const L2_SUM_OF_SQUARES: &str = r#"
MAIN_FUNCTION($0) {
  __local float4 partial[32];
  int slice = ucl::GetLocalId<0>();
  int head = ucl::GetGroupId<0>();
  int row = ucl::GetGroupId<1>();
  float4 x = args.x.Read(head, row, slice);
  partial[slice] = x * x;
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice < 8) {
    int at = slice * 4;
    float4 subtotal = partial[at];
    subtotal += partial[at + 1];
    subtotal += partial[at + 2];
    subtotal += partial[at + 3];
    partial[at] = subtotal;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice == 0) {
    float4 sum = partial[0];
    for (int i = 4; i < 32; i += 4) sum += partial[i];
    sum.x += sum.y;
    sum.x += sum.z;
    sum.x += sum.w;
    args.output.Write(sum, head, row, 0);
  }
}
"#;

pub(super) fn paired_l2_normalize(
    q_epsilon: u32,
    k_epsilon: u32,
    q_flat: bool,
    k_flat: bool,
) -> String {
    let coords = |flat| {
        if flat {
            "row, 0, head * 32 + slice"
        } else {
            "head, row, slice"
        }
    };
    let q = coords(q_flat);
    let k = coords(k_flat);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  __local float4 partial[32];
  __local float denominator;
  int slice = ucl::GetLocalId<0>();
  int head = ucl::GetGroupId<0>();
  int row = ucl::GetGroupId<1>();
  int port = ucl::GetGlobalId<2>();
  float4 value;
  if (port == 0) value = args.q.Read({q});
  else value = args.k.Read({k});
  partial[slice] = value * value;
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice < 8) {{
    int at = slice * 4;
    float4 subtotal = partial[at];
    subtotal += partial[at + 1];
    subtotal += partial[at + 2];
    subtotal += partial[at + 3];
    partial[at] = subtotal;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice == 0) {{
    float4 sum = partial[0];
    for (int i = 4; i < 32; i += 4) sum += partial[i];
    sum.x += sum.y;
    sum.x += sum.z;
    sum.x += sum.w;
    float epsilon = ucl::Reinterpret<uint, float>(port == 0 ? {q_epsilon}u : {k_epsilon}u);
    denominator = sqrt(sum.x + epsilon);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  float4 result = value / ucl::Init<float4>(denominator);
  if (port == 0) {{
    args.q_out.Write(result, head, row, slice);
  }} else {{
    args.k_out.Write(result, head, row, slice);
  }}
}}
"#
    )
}

pub(super) struct L2Normalization {
    pub(super) input: ValueId,
    pub(super) square: NodeId,
    pub(super) reduce: NodeId,
    pub(super) shift: NodeId,
    pub(super) root: NodeId,
    pub(super) divide: NodeId,
    pub(super) epsilon_bits: u32,
}

// Recognize the exclusive square and sum in a per-head L2 normalization.
pub(super) fn l2_square_reduction(
    graph: &Graph,
    matched: &nxrt_ir::pattern::Match<'_>,
) -> Option<L2Normalization> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let standard = |node: &Node, version| {
        node.is_default_domain()
            && node.attributes.is_empty()
            && graph.effective_opset(node).is_some_and(|v| v >= version)
    };
    let square = graph.node(capture_node(matched, "sq").ok()?);
    let reduction = graph.node(capture_node(matched, "sum").ok()?);
    let add = graph.node(capture_node(matched, "shifted").ok()?);
    let root = graph.node(capture_node(matched, "norm").ok()?);
    let divide = graph.node(capture_node(matched, "out").ok()?);
    if !standard(square, 7)
        || !standard(add, 7)
        || !standard(root, 6)
        || !standard(divide, 7)
        || !reduction.is_default_domain()
        || graph
            .effective_opset(reduction)
            .is_none_or(|version| version < 13)
        || reduction
            .attr("keepdims")
            .is_some_and(|attr| attr.as_int() != Some(1))
        || !reduction.attributes.keys().all(|name| name == "keepdims")
        || !matches!(
            constant_i64(graph, reduction, 1).ok()?.as_slice(),
            [-1] | [3]
        )
    {
        return None;
    }
    let x = capture_value(matched, "x").ok()?;
    let square_value = capture_value(matched, "sq").ok()?;
    let sum = capture_value(matched, "sum").ok()?;
    let epsilon = capture_value(matched, "epsilon").ok()?;
    let shifted = capture_value(matched, "shifted").ok()?;
    let norm = capture_value(matched, "norm").ok()?;
    let out = capture_value(matched, "out").ok()?;
    if !graph.is_constant_initializer(epsilon)
        || [x, square_value, sum, shifted, norm, out]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let WeightRef::Inline(data) = graph.initializers().get(&epsilon)? else {
        return None;
    };
    if data.dtype != DataType::Float32 || !matches!(data.dims.as_slice(), [] | [1]) {
        return None;
    }
    let epsilon_val = f32::from_le_bytes(data.data.as_ref().try_into().ok()?);
    if !epsilon_val.is_finite() || epsilon_val <= 0.0 {
        return None;
    }
    let shape = logical_shape(graph, x).ok()?;
    let [1, rows, heads, width] = *shape.as_slice() else {
        return None;
    };
    if width != 4 * 32
        || logical_shape(graph, out).ok()? != shape
        || logical_shape(graph, square_value).ok()? != shape
        || [sum, shifted, norm]
            .into_iter()
            .any(|id| logical_shape(graph, id).ok().as_deref() != Some(&[1, rows, heads, 1]))
    {
        return None;
    }
    Some(L2Normalization {
        input: x,
        square: square.id(),
        reduce: reduction.id(),
        shift: add.id(),
        root: root.id(),
        divide: divide.id(),
        epsilon_bits: epsilon_val.to_bits(),
    })
}

pub(super) fn graph_reduction(graph: &Graph, node: &Node) -> Option<crate::reduction::Reduction> {
    let spec = crate::reduction::Reduction::for_node(node, graph.effective_opset(node)?)?;
    (spec.graph_primitive().is_some()
        || node.input_values().next().is_some_and(|id| {
            spec.graph_scan(graph.value(id).dtype())
                && constant_i64_tensor(graph, node, 1, 0).is_ok()
                && (graph.value(id).dtype() != DataType::Float32
                    || graph.value(id).tensor_shape().is_some_and(|s| s.len() <= 4))
        })
        || spec.graph_l2()
        || (spec.graph_sum_square()
            && node
                .input_values()
                .next()
                .is_some_and(|id| graph.value(id).dtype() == DataType::Float32)))
    .then_some(spec)
}

// Only fold immutable, batch-uniform lengths. A scalar Expand is the
// usual spelling when a sliced query attends a complete prefix.
pub(super) fn uniform_attention_length(graph: &Graph, node: &Node) -> Option<i64> {
    let id = node.inputs().get(6).copied().flatten()?;
    if graph.value(id).dtype() != DataType::Int64 {
        return None;
    }
    if let Ok(lengths) = constant_i64(graph, node, 6) {
        let first = *lengths.first()?;
        return (logical_shape(graph, id).ok()? == [lengths.len()]
            && lengths.iter().all(|&n| n == first))
        .then_some(first);
    }
    let expand = graph.node(graph.value(id).producer()?);
    if !expand.is_default_domain() || expand.op_type != "Expand" {
        return None;
    }
    let [length] = *constant_i64_tensor(graph, expand, 0, 0).ok()?.as_slice() else {
        return None;
    };
    Some(length)
}

pub(in crate::drift) fn constant_i64(graph: &Graph, node: &Node, slot: usize) -> Result<Vec<i64>> {
    constant_i64_tensor(graph, node, slot, 1)
}

pub(super) fn constant_i64_tensor(
    graph: &Graph,
    node: &Node,
    slot: usize,
    rank: usize,
) -> Result<Vec<i64>> {
    let id = node.inputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            node,
            format!("input slot {slot} requires an immutable rank-{rank} INT64 parameter"),
        )
    })?;
    if let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&id)
        && graph.is_constant_initializer(id)
    {
        if tensor.dtype != DataType::Int64
            || tensor.dims.len() != rank
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
        {
            return Err(unsupported(
                node,
                format!("input slot {slot} has invalid INT64 parameter storage"),
            ));
        }
        return nxrt_ir::read_vec_le::<i64>(&tensor.data).map_err(|error| unsupported(node, error));
    }
    if let Some(producer_id) = graph.value(id).producer() {
        let producer = graph.node(producer_id);
        if producer.is_default_domain() && producer.op_type == "Constant" {
            if let Some(nxrt_ir::Attribute::Tensor(tensor)) = producer.attr("value") {
                if tensor.dtype != DataType::Int64
                    || tensor.dims.len() != rank
                    || tensor.checked_expected_bytes() != Some(tensor.data.len())
                {
                    return Err(unsupported(
                        node,
                        format!("input slot {slot} has invalid Constant INT64 parameter storage"),
                    ));
                }
                return nxrt_ir::read_vec_le::<i64>(&tensor.data)
                    .map_err(|error| unsupported(node, error));
            }
            if rank == 1
                && let Some(nxrt_ir::Attribute::Ints(values)) = producer.attr("value_ints")
            {
                return Ok(values.clone());
            }
            if rank == 0
                && let Some(nxrt_ir::Attribute::Int(value)) = producer.attr("value_int")
            {
                return Ok(vec![*value]);
            }
        }
    }
    Err(unsupported(
        node,
        format!("input slot {slot} requires an immutable rank-{rank} INT64 parameter"),
    ))
}

pub(super) fn emit_static_fill(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    output: ValueId,
) -> Result<Value> {
    let shape = logical_shape(graph, output)?;
    let dtype = graph.value(output).dtype();
    let invalid_value = || unsupported(node, "fill requires a matching static shape and one value");
    let vector = match dtype {
        DataType::Int64 => {
            let value = int64_fill_value(graph, node, &shape).ok_or_else(invalid_value)?;
            let low = value as u32;
            let high = (value >> 32) as u32;
            format!(
                "int4(ucl::Reinterpret<uint, int>({low}u), ucl::Reinterpret<uint, int>({high}u), \
                 ucl::Reinterpret<uint, int>({low}u), ucl::Reinterpret<uint, int>({high}u))"
            )
        }
        DataType::Float32 if static_fill_shape(graph, node, &shape).is_some() => {
            let bits = match node.attr("value") {
                None if node.attributes.is_empty() => 0,
                Some(nxrt_ir::Attribute::Tensor(value))
                    if node.attributes.len() == 1 && value.dtype == dtype && value.dims == [1] =>
                {
                    u32::from_le_bytes(
                        value
                            .data
                            .as_slice()
                            .try_into()
                            .map_err(|_| invalid_value())?,
                    )
                }
                _ => return Err(invalid_value()),
            };
            format!("float4(ucl::Reinterpret<uint, float>({bits}u))")
        }
        _ => return Err(invalid_value()),
    };
    let result = tensor(graph, output)?;
    let words = i32::try_from(result.bytes / 4)
        .map_err(|_| unsupported(node, "static fill exceeds Metal word indexing limits"))?;
    let scalar = if dtype == DataType::Int64 {
        Scalar::I32
    } else {
        Scalar::F32
    };
    let flat = Tensor::new([1, 1, 1, words], scalar)?;
    let grid = crate::region::builder::word_grid(words as usize);
    let [gx, gy, _] = grid;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  args.output.Write({vector}, 0, 0, slice);
}}
"#
    );
    // SAFETY: each invocation owns an output slice. INT64 uses one
    // low/high word pair per element and FP32 uses one scalar per element.
    let values = unsafe {
        builder.shader(
            &shader,
            &[],
            &[(c"output", flat)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&values[0], result.shape())
}

fn static_fill_shape(graph: &Graph, node: &Node, shape: &[usize]) -> Option<()> {
    if !node.is_default_domain()
        || node.op_type != "ConstantOfShape"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || node.inputs().len() != 1
        || graph.effective_opset(node)? < 9
        || constant_i64(graph, node, 0)
            .ok()?
            .into_iter()
            .map(usize::try_from)
            .ne(shape.iter().copied().map(Ok))
    {
        return None;
    }
    Some(())
}

pub(in crate::drift) fn int64_fill_value(
    graph: &Graph,
    node: &Node,
    shape: &[usize],
) -> Option<i64> {
    static_fill_shape(graph, node, shape)?;
    if node.attributes.len() != 1 {
        return None;
    }
    let nxrt_ir::Attribute::Tensor(value) = node.attr("value")? else {
        return None;
    };
    if value.dtype != DataType::Int64 || value.dims != [1] {
        return None;
    }
    Some(i64::from_le_bytes(value.data.as_slice().try_into().ok()?))
}

pub(super) fn static_slice_plan(
    graph: &Graph,
    node: &Node,
    opset: u64,
    shape: &[usize],
    expected: &[usize],
) -> Result<Vec<nxrt_ep_api::slice::SliceAxisPlan>> {
    if !crate::slice::is_slice(node, opset) {
        return Err(unsupported(node, "unsupported Slice signature"));
    }
    let starts = constant_i64(graph, node, 1)?;
    let ends = constant_i64(graph, node, 2)?;
    let optional = |slot| {
        node.inputs()
            .get(slot)
            .copied()
            .flatten()
            .map(|_| constant_i64(graph, node, slot))
            .transpose()
    };
    let axes = optional(3)?;
    let steps = optional(4)?;
    let (axes, steps) =
        nxrt_ep_api::slice::slice_axes_steps(starts.len(), axes.as_deref(), steps.as_deref());
    let plan = nxrt_ep_api::slice::slice_plan(shape, &starts, &ends, &axes, &steps)?;
    if !plan
        .iter()
        .map(|axis| axis.count)
        .eq(expected.iter().copied())
        || expected.contains(&0)
    {
        return Err(unsupported(
            node,
            "Slice needs a nonempty result matching its declared output",
        ));
    }
    Ok(plan)
}

fn gather_bounds(
    graph: &Graph,
    node: &Node,
    opset: u64,
    shape: &[usize],
    expected: &[usize],
    source: [i32; 4],
) -> Result<([i32; 4], [i32; 4])> {
    let dtype = graph
        .value(
            node.inputs()
                .first()
                .copied()
                .flatten()
                .ok_or_else(|| unsupported(node, "Gather needs a data input"))?,
        )
        .dtype();
    let coordinates = if node.op_type == "Gather" {
        let axis = crate::gather::GatherShape::axis(node, opset, shape.len())
            .ok_or_else(|| unsupported(node, "unsupported Gather signature or axis"))?;
        vec![(
            axis,
            *constant_i64_tensor(graph, node, 1, 0)?
                .first()
                .ok_or_else(|| unsupported(node, "Gather requires a scalar index"))?,
        )]
    } else {
        if crate::gather::GatherNd::batch_dims(node, opset) != Some(0) {
            return Err(unsupported(
                node,
                "whole-graph GatherND requires an unbatched constant tuple",
            ));
        }
        let tuple = constant_i64(graph, node, 1)?;
        if !(1..=shape.len()).contains(&tuple.len()) {
            return Err(unsupported(
                node,
                "GatherND tuple length exceeds data rank or is empty",
            ));
        }
        tuple.into_iter().enumerate().collect()
    };
    let kept = retained_axes(shape);
    if kept.len() > 4 {
        return Err(unsupported(node, "Gather exceeds four non-unit axes"));
    }
    let mut start = [0; 4];
    let mut end = source;
    for &(axis, index) in &coordinates {
        let extent = i64::try_from(shape[axis])
            .map_err(|_| unsupported(node, "gather extent exceeds signed index range"))?;
        let index = if index < 0 { index + extent } else { index };
        if !(0..extent).contains(&index) {
            return Err(unsupported(
                node,
                "gather index is outside the selected axis",
            ));
        }
        if let Some(slot) = kept.iter().position(|&candidate| candidate == axis) {
            let wire_axis = 4 - kept.len() + slot;
            let words = if dtype == DataType::Int64 && wire_axis == 3 {
                2
            } else {
                1
            };
            start[wire_axis] = i32::try_from(index * words)
                .map_err(|_| unsupported(node, "gather offset exceeds GPU index range"))?;
            end[wire_axis] = start[wire_axis] + words as i32;
        }
    }
    let mut gathered = shape.to_vec();
    for (axis, _) in coordinates.into_iter().rev() {
        gathered.remove(axis);
    }
    if gathered != expected {
        return Err(unsupported(
            node,
            "gather output shape differs from the declaration",
        ));
    }
    Ok((start, end))
}

fn check_tile(graph: &Graph, node: &Node, shape: &[usize], expected: &[usize]) -> Result<()> {
    let repeats = constant_i64(graph, node, 1)?;
    if repeats.len() != shape.len()
        || expected.len() != shape.len()
        || shape
            .iter()
            .zip(&repeats)
            .zip(expected)
            .any(|((&extent, &repeat), &out)| {
                usize::try_from(repeat)
                    .ok()
                    .and_then(|n| extent.checked_mul(n))
                    != Some(out)
            })
    {
        return Err(unsupported(
            node,
            format!("Tile repeats {repeats:?} do not map {shape:?} to {expected:?}"),
        ));
    }
    Ok(())
}
fn check_expand(
    graph: &Graph,
    node: &Node,
    shape: &[usize],
    expected: &[usize],
) -> Result<Vec<usize>> {
    let target = constant_i64(graph, node, 1)?
        .into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| unsupported(node, format!("invalid Expand extent: {error}")))?;
    let inferred =
        nxrt_ir::broadcast_shapes(shape, &target).map_err(|error| unsupported(node, error))?;
    if inferred != expected {
        return Err(unsupported(
            node,
            "Expand result disagrees with the declared shape",
        ));
    }
    Ok(inferred)
}

/// Static FP32 views whose parameters are compiler facts. These nodes
/// need no layout discovery or runtime index binding. Match the emitter's
/// concrete geometry before committing to direct replay.
pub(super) fn replay_view(graph: &Graph, node: &Node, opset: u64, output: ValueId) -> Option<()> {
    let x = node.inputs().first().copied().flatten()?;
    let fp = |id| {
        (graph.try_value(id)?.dtype() == DataType::Float32)
            .then(|| logical_shape(graph, id).ok())?
    };
    let shape = fp(x)?;
    let expected = fp(output)?;
    let source = tensor(graph, x).ok()?.shape();
    tensor(graph, output).ok()?;
    if node.op_type == "Concat" {
        let inputs = node
            .inputs()
            .iter()
            .map(|id| fp((*id)?))
            .collect::<Option<Vec<_>>>()?;
        let (_, dims) = crate::concat::output_shape(node.attr("axis")?.as_int()?, &inputs)?;
        return (node.attributes.len() == 1 && dims == expected).then_some(());
    }
    if node.op_type == "Transpose" {
        let plan = crate::transpose::FlatTranspose::parse(node, opset, &[shape])?;
        return (plan.output_shape() == expected).then_some(());
    }
    if !is_static_view(node) {
        return None;
    }
    for (slot, id) in node.inputs().iter().enumerate().skip(1) {
        let Some(id) = *id else { continue };
        // Scalar Gather takes the runtime index path unless backed by an
        // initializer. Pad fill has its own immutable FP32 scalar contract.
        if !graph.is_constant_initializer(id)
            && (node.op_type == "Gather"
                || !graph
                    .value(id)
                    .producer()
                    .is_some_and(|p| plan::constant_parameter(graph, graph.node(p))))
        {
            return None;
        }
        if node.op_type == "Pad" && slot == 2 {
            if !fp(id)?.is_empty() {
                return None;
            }
            continue;
        }
        let dims = logical_shape(graph, id).ok()?;
        if graph.value(id).dtype() != DataType::Int64 {
            return None;
        }
        if node.op_type == "Gather" {
            if !dims.is_empty() {
                return None;
            }
        } else if dims != [constant_i64(graph, node, slot).ok()?.len()] {
            return None;
        }
    }
    if let Some(layout) = crate::word_layout::WordLayout::for_node(node, opset) {
        let params = if layout.has_parameters() {
            constant_i64(graph, node, 1).ok()?
        } else {
            Vec::new()
        };
        return (layout.output_shape(&shape, &params)? == expected).then_some(());
    }
    match node.op_type.as_str() {
        "Gather" | "GatherND" if matches!(node.inputs(), [Some(_), Some(_)]) => {
            gather_bounds(graph, node, opset, &shape, &expected, source).ok()?;
        }
        "Slice" if retained_axes(&shape).len() <= 4 => {
            static_slice_plan(graph, node, opset, &shape, &expected).ok()?;
        }
        "Pad" if constant_pad_schema(graph, node, output, opset) => {
            constant_pad(graph, node, &shape, output).ok()?;
        }
        "Pad"
            if matches!(
                indexed_pad_plan(graph, node, output, opset),
                Some(IndexedPad::Concrete(..))
            ) => {}
        "Tile" if crate::repeat::is_tile(node, opset) => {
            check_tile(graph, node, &shape, &expected).ok()?
        }
        "Expand" if crate::repeat::is_expand(node, opset) => {
            check_expand(graph, node, &shape, &expected).ok()?;
        }
        _ => return None,
    }
    Some(())
}

pub(super) fn emit_view(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    output: ValueId,
    opset: u64,
) -> Result<Value> {
    let input_id = node
        .inputs()
        .first()
        .copied()
        .flatten()
        .ok_or_else(|| unsupported(node, "missing data input"))?;
    let shape = logical_shape(graph, input_id)?;
    let expected = logical_shape(graph, output)?;
    let dtype = graph.value(input_id).dtype();
    if dtype != graph.value(output).dtype()
        || !(matches!(dtype, DataType::Float32 | DataType::Bool | DataType::Int64)
            || (matches!(dtype, DataType::Float16 | DataType::BFloat16)
                && (crate::slice::is_slice(node, opset) || crate::repeat::is_expand(node, opset)))
            || (is_flat_packed_float(dtype)
                && crate::word_layout::WordLayout::for_node(node, opset).is_some()))
    {
        return Err(unsupported(
            node,
            "view requires matching FP32, BOOL or INT64 storage, a packed half Slice or Expand, or a shape-only packed float layout",
        ));
    }
    if node.op_type == "Pad" {
        return emit_pad(graph, builder, node, Some(input), &shape, output, opset);
    }
    if matches!(node.op_type.as_str(), "Gather" | "GatherND") {
        let (start, end) = gather_bounds(graph, node, opset, &shape, &expected, input.shape())?;
        let selected = if start == [0; 4] && end == input.shape() {
            input.clone()
        } else {
            builder.slice(input, start, end, [1; 4])?
        };
        return builder.reshape(&selected, tensor(graph, output)?.shape());
    }
    if crate::repeat::is_tile(node, opset) {
        check_tile(graph, node, &shape, &expected)?;
        let target = tensor(graph, output)?.shape();
        if dtype == DataType::Float32
            && (retained_axes(&shape).len() > 4 || retained_axes(&expected).len() > 4)
        {
            return emit_nd_tile(builder, node, input, &shape, &expected, target);
        }
        let input_wire = if dtype == DataType::Float32 {
            aligned_wire(&shape, &expected)
                .ok_or_else(|| unsupported(node, "Tile alignment exceeds BHWC limits"))?
        } else {
            input.shape()
        };
        let input = builder.reshape(input, input_wire)?;
        return if target == input_wire {
            Ok(input)
        } else {
            builder.tile(&input, target)
        };
    }
    if crate::repeat::is_expand(node, opset) {
        let inferred = check_expand(graph, node, &shape, &expected)?;
        let descriptor = tensor(graph, output)?;
        if matches!(dtype, DataType::Float16 | DataType::BFloat16) {
            // A broadcast is a strided read with zero stride on repeated axes.
            let mut padded = vec![1; inferred.len() - shape.len()];
            padded.extend_from_slice(&shape);
            let plan = padded
                .iter()
                .zip(&inferred)
                .map(|(&src, &count)| nxrt_ep_api::slice::SliceAxisPlan {
                    start: 0,
                    step: i64::from(src != 1),
                    count,
                })
                .collect::<Vec<_>>();
            return half_layout::slice(builder, input, &padded, &inferred, &plan, descriptor);
        }
        if inferred.len() > 4 {
            let wire = aligned_wire(&shape, &inferred)
                .ok_or_else(|| unsupported(node, "Expand alignment exceeds BHWC limits"))?;
            let input = builder.reshape(input, wire)?;
            return expand_wire(builder, &input, descriptor.shape());
        }
        return expand_wire(builder, input, descriptor.shape());
    }
    if node.op_type != "Slice" {
        let layout = crate::word_layout::WordLayout::for_node(node, opset)
            .ok_or_else(|| unsupported(node, "unsupported layout operator signature"))?;
        let parameters = if layout.has_parameters() {
            constant_i64(graph, node, 1)?
        } else {
            Vec::new()
        };
        if layout.output_shape(&shape, &parameters) != Some(expected) {
            return Err(unsupported(
                node,
                "layout result disagrees with the declared output shape",
            ));
        }
        return builder.reshape(input, tensor(graph, output)?.shape());
    }
    let plan = static_slice_plan(graph, node, opset, &shape, &expected)?;
    if matches!(dtype, DataType::Float16 | DataType::BFloat16) {
        return half_layout::slice(
            builder,
            input,
            &shape,
            &expected,
            &plan,
            tensor(graph, output)?,
        );
    }
    let paired = dtype == DataType::Int64;
    let axes = if dtype == DataType::Float32 {
        retained_axes(&shape)
    } else {
        (0..shape.len()).collect()
    };
    if axes.len() > 4 {
        return Err(unsupported(node, "Slice exceeds four non-unit axes"));
    }
    let unpack_axis = paired
        && plan
            .last()
            .is_some_and(|axis| axis.count > 1 && axis.step != 1);
    let source = if unpack_axis {
        let mut pair_shape = shape.clone();
        pair_shape.push(2);
        let wire = crate::bhwc(&pair_shape).ok_or_else(|| {
            unsupported(
                node,
                "strided INT64 channel slice needs room for a paired word axis",
            )
        })?;
        builder.reshape(input, wire)?
    } else {
        input.clone()
    };
    let (mut start, mut end, mut step) = ([0; 4], [1; 4], [1; 4]);
    if paired {
        end[3] = 2;
    }
    for (i, &logical_axis) in axes.iter().enumerate() {
        let axis = &plan[logical_axis];
        let wire_axis = 4 - axes.len() - usize::from(unpack_axis) + i;
        let stride = if axis.count == 1 { 1 } else { axis.step };
        let limit = axis.start + (axis.count as i64 - 1) * stride + stride.signum();
        let words = if paired && wire_axis == 3 { 2 } else { 1 };
        start[wire_axis] = i32::try_from(axis.start * words)
            .map_err(|_| unsupported(node, "slice start exceeds GPU index range"))?;
        end[wire_axis] = i32::try_from(limit * words)
            .map_err(|_| unsupported(node, "slice end exceeds GPU index range"))?;
        step[wire_axis] = i32::try_from(stride)
            .map_err(|_| unsupported(node, "slice step exceeds GPU index range"))?;
    }
    let result = builder.slice(&source, start, end, step)?;
    let expected = tensor(graph, output)?.shape();
    if result.shape() == expected {
        Ok(result)
    } else {
        builder.reshape(&result, expected)
    }
}

// The producer has already been lowered, so its constant mode, output
// geometry and immutable fill were validated by emit_pad.
pub(super) fn constant_pad_tail(graph: &Graph, value: ValueId, shape: &[usize]) -> Option<usize> {
    let pad = graph.node(graph.value(value).producer()?);
    if !pad.is_default_domain()
        || pad.op_type != "Pad"
        || nxrt_ir::pad::Parameters::parse(pad, graph.effective_opset(pad)?)
            .ok()?
            .mode
            != nxrt_ir::pad::Mode::Constant
        || !pad.overload.is_empty()
        || pad.has_runtime_artifact()
        || pad.inputs().get(3).is_some_and(Option::is_some)
    {
        return None;
    }
    let extent = *shape.last()?;
    let pads = constant_i64(graph, pad, 1).ok()?;
    let (tail, other) = pads.split_last()?;
    if pads.len() != 2 * shape.len() || other.iter().any(|&pad| pad != 0) {
        return None;
    }
    let tail = usize::try_from(*tail).ok().filter(|&tail| tail > 0)?;
    extent.checked_sub(tail)
}

// Only extents may be deferred until specialization. Runtime pad or axis
// inputs remain the responsibility of the standalone kernel.
pub(super) enum IndexedPad {
    Deferred,
    Concrete(nxrt_ir::pad::Mode, Vec<nxrt_ir::pad::PackedAxis>),
}

pub(super) fn indexed_pad_plan(
    graph: &Graph,
    node: &Node,
    output: ValueId,
    opset: u64,
) -> Option<IndexedPad> {
    let spec = nxrt_ir::pad::Parameters::parse(node, opset).ok()?;
    let input = node.inputs().first().copied().flatten()?;
    if opset < 11
        || spec.mode == nxrt_ir::pad::Mode::Constant
        || spec.value_input
        || graph.value(input).dtype() != DataType::Float32
        || graph.value(output).dtype() != DataType::Float32
    {
        return None;
    }
    let source = graph.value(input).tensor_shape()?;
    let target = graph.value(output).tensor_shape()?;
    if source.len() != target.len() {
        return None;
    }
    let pads = constant_i64(graph, node, 1).ok()?;
    let axes = if spec.axes_input {
        Some(constant_i64(graph, node, 3).ok()?)
    } else {
        None
    };
    // With immutable pads the graph compiler can defer just the lengths.
    // Probe a width that survives even a crop followed by reflection.
    // Never pass probe dimensions to the shader. Specialization repeats
    // the full IR plan and signed-index checks on concrete extents.
    let symbolic = source.iter().chain(target).any(|d| !d.is_static());
    if symbolic {
        let extent = pads.iter().try_fold(1usize, |n, p| {
            n.checked_add(usize::try_from(p.unsigned_abs()).ok()?)
        })?;
        if extent > i32::MAX as usize {
            return None;
        }
        let probe = source
            .iter()
            .map(|d| d.as_static().unwrap_or(extent))
            .collect::<Vec<_>>();
        let plan = spec.plan(&probe, Some(&pads), axes.as_deref()).ok()?;
        for ((x, y), axis) in source.iter().zip(target).zip(plan) {
            if x.as_static() == Some(0)
                || y.as_static() == Some(0)
                || (x.is_static() && y.as_static().is_some_and(|n| n != axis.output))
            {
                return None;
            }
        }
        return Some(IndexedPad::Deferred);
    }
    let shape = logical_shape(graph, input).ok()?;
    let result = logical_shape(graph, output).ok()?;
    for dims in [&shape, &result] {
        if !(1..=(i32::MAX - 3) as usize).contains(&nxrt_ir::checked_numel(dims)?) {
            return None;
        }
    }
    let plan = spec.plan(&shape, Some(&pads), axes.as_deref()).ok()?;
    plan.iter()
        .map(|a| a.output)
        .eq(result)
        .then_some(IndexedPad::Concrete(spec.mode, plan))
}

pub(super) fn constant_pad_schema(graph: &Graph, node: &Node, output: ValueId, opset: u64) -> bool {
    use nxrt_ir::Attribute;
    // Higher ranks use the flat Pad kernel, even when an outer
    // singleton would temporarily fit the four-axis graph view.
    node.inputs()
        .first()
        .copied()
        .flatten()
        .is_some_and(|id| graph.value(id).tensor_shape().is_some_and(|s| s.len() <= 4))
        && graph.value(output).dtype() == DataType::Float32
        && opset >= 11
        && (2..=if opset >= 18 { 4 } else { 3 }).contains(&node.inputs().len())
        && node.attributes.iter().all(|(key, attr)| {
            key == "mode" && matches!(attr, Attribute::String(mode) if mode == b"constant")
        })
}

// Fold only an immutable suffix on the selected axis. Keep the exact
// fill bits because the suffix can outrank real scores, even at -infinity.
pub(super) fn padded_topk(
    graph: &Graph,
    node: &Node,
) -> Option<(NodeId, fixed::banks::PaddedTopK)> {
    if node.op_type != "TopK"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, node)
    {
        return None;
    }
    let [Some(input), Some(_)] = *node.inputs() else {
        return None;
    };
    let [Some(values), Some(indices)] = *node.outputs() else {
        return None;
    };
    let pad = graph.node(graph.value(input).producer()?);
    if pad.op_type != "Pad"
        || !constant_pad_schema(graph, pad, input, graph.effective_opset(pad)?)
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, pad)
    {
        return None;
    }
    let shape = logical_shape(graph, input).ok()?;
    let spec = crate::top_k::TopK::parse(node, graph.effective_opset(node)?, shape.len())?;
    let scores = pad.inputs()[0]?;
    let original = logical_shape(graph, scores).ok()?;
    if !spec.last_axis() || constant_pad_tail(graph, input, &shape)? != *original.last()? {
        return None;
    }
    let [k] = *constant_i64(graph, node, 1).ok()?.as_slice() else {
        return None;
    };
    let call = fixed::banks::PaddedTopK {
        scores,
        values,
        indices,
        k,
        width: i64::try_from(*shape.last()?).ok()?,
        largest: i64::from(spec.largest()),
        fill_bits: i64::from(constant_pad(graph, pad, &original, input).ok()?.fill),
    };
    call.valid(graph)?;
    Some((pad.id(), call))
}

struct ConstantPad {
    result: Vec<usize>,
    per_axis: Vec<(i32, i32)>,
    fill: u32,
}

fn constant_pad(
    graph: &Graph,
    node: &Node,
    shape: &[usize],
    output: ValueId,
) -> Result<ConstantPad> {
    let pads = constant_i64(graph, node, 1)?;
    let axes = if node.inputs().get(3).is_some_and(Option::is_some) {
        let axes = constant_i64(graph, node, 3)?;
        nxrt_ir::squeeze::normalize_axes(&axes, shape.len())
            .map_err(|error| unsupported(node, error))?
    } else {
        (0..shape.len()).collect()
    };
    if pads.len() != axes.len() * 2 {
        return Err(unsupported(
            node,
            "Pad needs one before/after extent per axis",
        ));
    }
    let mut result = shape.to_vec();
    let mut per_axis = vec![(0i32, 0i32); shape.len()];
    for (slot, axis) in axes.iter().copied().enumerate() {
        let extent = |pad| {
            i32::try_from(pad)
                .ok()
                .filter(|&n| n >= 0)
                .ok_or_else(|| unsupported(node, "Pad requires nonnegative i32 extents"))
        };
        let lo = extent(pads[slot])?;
        let hi = extent(pads[axes.len() + slot])?;
        per_axis[axis] = (lo, hi);
        result[axis] = result[axis]
            .checked_add(lo as usize)
            .and_then(|n| n.checked_add(hi as usize))
            .ok_or_else(|| unsupported(node, "Pad extent overflows usize"))?;
    }
    if result != logical_shape(graph, output)? {
        return Err(unsupported(
            node,
            "Pad output shape differs from the declaration",
        ));
    }
    let fill = if let Some(Some(id)) = node.inputs().get(2) {
        let Some(WeightRef::Inline(value)) = graph
            .initializers()
            .get(id)
            .filter(|_| graph.is_constant_initializer(*id))
        else {
            return Err(unsupported(
                node,
                "Pad requires an immutable FP32 fill scalar",
            ));
        };
        if value.dtype != DataType::Float32 || !value.dims.is_empty() {
            return Err(unsupported(node, "Pad fill must be FP32 with scalar shape"));
        }
        let bits = value
            .data
            .as_ref()
            .try_into()
            .map_err(|_| unsupported(node, "invalid Pad fill storage"))?;
        u32::from_le_bytes(bits)
    } else {
        0
    };
    Ok(ConstantPad {
        result,
        per_axis,
        fill,
    })
}

pub(super) fn emit_pad(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    input: Option<&Value>,
    shape: &[usize],
    output: ValueId,
    opset: u64,
) -> Result<Value> {
    if !constant_pad_schema(graph, node, output, opset) {
        let Some(IndexedPad::Concrete(mode, plan)) = indexed_pad_plan(graph, node, output, opset)
        else {
            return Err(unsupported(
                node,
                "Pad requires a concrete supported FP32 padding plan",
            ));
        };
        let src = input.ok_or_else(|| unsupported(node, "indexed Pad requires nonempty input"))?;
        let code = crate::region::layout_shader::logical_pad(shape, &plan, mode, 0);
        let target = tensor(graph, output)?;
        // SAFETY: validated per-axis bounds and dense element counts keep
        // the input offsets and output coordinates in signed i32 range.
        let values =
            unsafe { builder.shader(&code, &[(c"src", src)], &[(c"output", target)], None, None) }?;
        return Ok(values[0].clone());
    }
    let ConstantPad {
        result,
        per_axis,
        fill,
    } = constant_pad(graph, node, shape, output)?;
    match input {
        Some(input) if result == shape => Ok(input.clone()),
        Some(input) => {
            let kept = retained_axes(&result);
            if kept.len() > 4 {
                return Err(unsupported(node, "Pad output exceeds four non-unit axes"));
            }
            let (mut before, mut after) = ([0; 4], [0; 4]);
            for (axis, &(lo, hi)) in per_axis.iter().enumerate() {
                if let Some(slot) = kept.iter().position(|&k| k == axis) {
                    let wire = 4 - kept.len() + slot;
                    before[wire] = lo;
                    after[wire] = hi;
                } else if lo != 0 || hi != 0 {
                    return Err(unsupported(node, "Pad cannot pad a dropped unit axis"));
                }
            }
            let aligned = if shape.len() > 4 {
                let wire = aligned_wire(shape, &result)
                    .ok_or_else(|| unsupported(node, "Pad input alignment exceeds BHWC limits"))?;
                if input.shape() == wire {
                    input.clone()
                } else {
                    builder.reshape(input, wire)?
                }
            } else {
                input.clone()
            };
            let padded = builder.pad(&aligned, before, after, fill)?;
            let target = tensor(graph, output)?.shape();
            if padded.shape() == target {
                Ok(padded)
            } else {
                builder.reshape(&padded, target)
            }
        }
        None => {
            let target = tensor(graph, output)?;
            let scalar =
                builder.constant(Tensor::new([1; 4], Scalar::F32)?, &fill.to_le_bytes())?;
            expand_wire(builder, &scalar, target.shape())
        }
    }
}

pub(super) fn expand_wire(builder: &mut Builder, input: &Value, shape: [i32; 4]) -> Result<Value> {
    if input.shape() == shape {
        Ok(input.clone())
    } else {
        builder.tile(input, shape)
    }
}

pub(super) fn broadcast_binary(
    builder: &mut Builder,
    node: &Node,
    op: Binary,
    left: &Value,
    right: &Value,
) -> Result<Value> {
    let a = left.shape();
    let b = right.shape();
    let mut shape = a;
    for ((extent, left), right) in shape.iter_mut().zip(a).zip(b) {
        if left != right && left != 1 && right != 1 {
            return Err(unsupported(
                node,
                format!("incompatible broadcast shapes {a:?} and {b:?}"),
            ));
        }
        *extent = left.max(right);
    }
    if a == shape {
        return builder.binary(op, left, right);
    }
    if b == shape && matches!(op, Binary::Add | Binary::Mul) {
        return builder.binary(op, right, left);
    }
    let left = expand_wire(builder, left, shape)?;
    builder.binary(op, &left, right)
}

pub(super) fn emit_selection(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    op: crate::SelectOp,
    inputs: &[Value],
    output: ValueId,
) -> Result<Option<Value>> {
    use crate::SelectOp;
    let types: Vec<_> = node
        .input_values()
        .map(|id| graph.value(id).dtype())
        .collect();
    let output_type = graph.value(output).dtype();
    let word_predicate = matches!(
        (op, types.as_slice(), output_type),
        (
            SelectOp::And | SelectOp::Or | SelectOp::Xor,
            [DataType::Bool, DataType::Bool],
            DataType::Bool
        ) | (SelectOp::Not, [DataType::Bool], DataType::Bool)
            | (
                SelectOp::Equal,
                [DataType::Bool, DataType::Bool],
                DataType::Bool
            )
            | (
                SelectOp::Equal
                    | SelectOp::Less
                    | SelectOp::LessOrEqual
                    | SelectOp::Greater
                    | SelectOp::GreaterOrEqual,
                [DataType::Float32, DataType::Float32],
                DataType::Bool
            )
    );
    let integer = match (op, types.as_slice(), output_type) {
        (
            SelectOp::Where,
            [DataType::Bool, DataType::Float32, DataType::Float32],
            DataType::Float32,
        ) => false,
        (SelectOp::Where, [DataType::Bool, DataType::Int64, DataType::Int64], DataType::Int64)
        | (
            SelectOp::Equal
            | SelectOp::Less
            | SelectOp::LessOrEqual
            | SelectOp::Greater
            | SelectOp::GreaterOrEqual,
            [DataType::Int64, DataType::Int64],
            DataType::Bool,
        ) => true,
        _ if word_predicate => false,
        _ => return Ok(None),
    };
    let shapes = node
        .input_values()
        .map(|id| logical_shape(graph, id))
        .collect::<Result<Vec<_>>>()?;
    let shape = shapes.iter().try_fold(Vec::new(), |out, shape| {
        nxrt_ir::broadcast_shapes(&out, shape).map_err(|error| unsupported(node, error))
    })?;
    if shape != logical_shape(graph, output)? {
        return Err(unsupported(
            node,
            "selection broadcast result differs from the declared shape",
        ));
    }
    let tensor = tensor(graph, output)?;
    let (source, operands) = if integer {
        let wire_shapes = shapes
            .iter()
            .map(|s| {
                crate::bhwc(s)
                    .ok_or_else(|| unsupported(node, "selection operand exceeds BHWC limits"))
            })
            .collect::<Result<Vec<_>>>()?;
        (
            crate::select_shader::int64_predicate_source(op, &wire_shapes)?,
            inputs.to_vec(),
        )
    } else {
        let operands = inputs
            .iter()
            .zip(&shapes)
            .map(|(input, logical)| {
                let aligned = aligned_wire(logical, &shape)
                    .ok_or_else(|| unsupported(node, "selection exceeds four broadcast axes"))?;
                builder.reshape(input, aligned)
            })
            .collect::<Result<Vec<_>>>()?;
        let wires = operands.iter().map(Value::shape).collect::<Vec<_>>();
        let source = crate::select_shader::selection_source(op, &wires, tensor.shape())?;
        (source, operands)
    };
    let bindings: Vec<_> = [c"left", c"right", c"other"]
        .into_iter()
        .zip(&operands)
        .collect();
    // SAFETY: the shared selection shaders read validated broadcast operands
    // and emit one matching result with the declared word or FP32 storage.
    let result = unsafe { builder.shader(&source, &bindings, &[(c"output", tensor)], None, None) }?;
    Ok(Some(result[0].clone()))
}
