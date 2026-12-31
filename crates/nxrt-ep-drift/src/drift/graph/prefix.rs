//! Group private projections and metadata-sized regions around runtime views.
use super::*;
use std::{borrow::Cow, collections::HashSet};

pub(crate) struct Fuse;
pub(crate) const OP: &str = "ComputePrefix";

// Prefix is a physical partition with a portable graph body. A reloaded
// GraphProto has a fresh value namespace and inherits the model's imports.
// Formal ports are positional. Never join the two arenas by numeric ID.
pub(crate) fn body<'a>(g: &'a Graph, n: &'a Node) -> Option<Cow<'a, Graph>> {
    if !crate::drift::rewrite::dense_call(g, n, OP) || n.attributes.len() != 1 {
        return None;
    }
    let nxrt_ir::Attribute::Graph(raw) = n.attr("body")? else {
        return None;
    };
    let mut inner = Cow::Borrowed(g.subgraph(n.id(), &"body".into()).unwrap_or(raw));
    if inner.opset_imports().is_empty() {
        inner.to_mut().set_opset_imports(g.opset_imports().clone());
    }
    let compatible = |outer: &[Option<ValueId>], formal: &[ValueId]| {
        outer.len() == formal.len()
            && outer.iter().zip(formal).all(|(&x, &y)| {
                let Some(lhs) = x.and_then(|id| g.try_value(id)) else {
                    return false;
                };
                let Some(rhs) = inner.try_value(y) else {
                    return false;
                };
                lhs.tensor_dtype().is_some()
                    && lhs.tensor_dtype() == rhs.tensor_dtype()
                    && lhs.tensor_shape() == rhs.tensor_shape()
            })
    };
    if !compatible(n.inputs(), inner.inputs())
        || !compatible(n.outputs(), inner.outputs())
        || inner.inputs().iter().any(|&id| inner.is_initializer(id))
        || !inner.subgraphs().is_empty()
        || inner.nodes().values().any(|op| {
            op.has_runtime_artifact()
                || !op.overload.is_empty()
                || op.domain() == crate::drift::DRIFT_DOMAIN && op.op_type == OP
        })
        || !admits_source_on_backend(&inner, || true)
        || !allows_graph_grouping(&inner)
    {
        return None;
    }
    Some(inner)
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "DriftComputePrefix"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.captured_inputs_by_node().is_empty() {
            return Ok(());
        }
        // A control output can prevent whole-graph compilation even without
        // runtime views. Keep complete graphs intact when they are supported.
        let views = g
            .nodes()
            .values()
            .any(|n| runtime_parameter(g, n).is_some());
        if !views
            && (!g.nodes().values().any(|n| {
                n.is_default_domain()
                    && (matches!(n.op_type.as_str(), "TopK" | "NonZero")
                        || packed_convolution(g, n)
                        || half_projection::is_product(g, n))
            }) || admits_source_on_backend(g, || true))
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let positions = order
            .iter()
            .copied()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect::<HashMap<_, _>>();
        let mut groups = if views {
            plan(g, &order).into_iter().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if groups.is_empty()
            && g.nodes()
                .values()
                .any(|n| n.is_default_domain() && n.op_type == "NonZero")
        {
            groups = static_segments(g, &order);
        }
        let mut claimed = groups
            .iter()
            .flat_map(|(ids, _)| ids.iter().copied())
            .collect::<HashSet<_>>();
        for &id in &order {
            if g.node(id).op_type == "TopK"
                && !claimed.contains(&id)
                && let Some(group) = selection(g, id, &positions, &claimed)
            {
                claimed.extend(group.0.iter().copied());
                groups.push(group);
            }
        }
        if groups.is_empty() && !views {
            groups = projection_regions(g, &order, &positions);
        }
        if !groups.is_empty() {
            crate::drift::rewrite::install(g, groups)?;
        }
        Ok(())
    }
}

// A data-dependent row count interrupts a static Metal plan. Group static
// computations by their last dynamic dependency so that contracting any
// group cannot create a cycle through the intervening dynamic kernels.
fn static_segments(g: &Graph, order: &[NodeId]) -> Vec<(Vec<NodeId>, Node)> {
    let mut depth = HashMap::new();
    let mut segments = std::collections::BTreeMap::<usize, Vec<NodeId>>::new();
    for &id in order {
        let n = g.node(id);
        let level = n
            .input_values()
            .filter_map(|v| g.value(v).producer())
            .filter_map(|p| depth.get(&p).copied())
            .max()
            .unwrap_or(0);
        // Keep shape-driven fills and predicates feeding NonZero outside.
        // A graph boundary cannot export Drift's internal BOOL words.
        let fixed = n.input_values().chain(n.output_values()).all(|v| {
            g.value(v)
                .tensor_shape()
                .is_some_and(|s| s.iter().all(|d| d.is_static()))
        });
        if fixed
            && !matches!(n.op_type.as_str(), "NonZero" | "ConstantOfShape")
            && !n.output_values().any(|v| {
                g.value(v).dtype() == DataType::Bool
                    && g.consumers(v)
                        .iter()
                        .any(|&c| g.node(c).op_type == "NonZero")
            })
        {
            segments.entry(level).or_default().push(id);
            depth.insert(id, level);
        } else {
            depth.insert(id, level + 1);
        }
    }
    segments
        .into_values()
        .filter(|ids| {
            ids.len() > 1
                && ids.iter().any(|&id| {
                    matches!(g.node(id).op_type.as_str(), "Gemm" | "MatMul" | "Attention")
                })
        })
        .filter_map(|ids| {
            let members = ids.iter().copied().collect();
            extract(g, ids, &members)
        })
        .collect()
}

// A private Shape is resolved when the region specializes on concrete
// input dimensions. Never feed an external shape tensor to a packed view.
fn projection_view(g: &Graph, n: &Node) -> bool {
    let mut inputs = n.input_values();
    let narrow = |x| matches!(g.value(x).dtype(), DataType::Float16 | DataType::BFloat16);
    if !inputs.next().is_some_and(narrow) {
        return false;
    }
    let inline = |id| {
        g.is_constant_initializer(id) && matches!(g.initializer(id), Some(WeightRef::Inline(_)))
    };
    match n.op_type.as_str() {
        "Shape" => true,
        "Reshape" => inputs.next().is_some_and(|id| {
            inline(id)
                || (!g.value(id).is_graph_output()
                    && g.uses(id).len() == 1
                    && g.value(id).producer().is_some_and(|p| {
                        let shape = g.node(p);
                        shape.is_default_domain()
                            && shape.op_type == "Shape"
                            && shape.input_values().next().is_some_and(narrow)
                    }))
        }),
        _ => crate::slice::is_slice(n, g.effective_opset(n).unwrap_or(0)) && inputs.all(inline),
    }
}

// Walk backwards from each result. A producer can join once all of its
// consumers are inside, including a normalization shared by Q, K and V.
fn projection_regions(
    g: &Graph,
    order: &[NodeId],
    positions: &HashMap<NodeId, usize>,
) -> Vec<(Vec<NodeId>, Node)> {
    let mut regions: Vec<HashSet<NodeId>> = Vec::new();
    let mut siblings = HashMap::<ValueId, usize>::new();
    let mut visited = HashSet::new();
    let matcher = OnceCell::new();
    let eligible = |id| {
        let n = g.node(id);
        if crate::layer_normalization::Spec::packed_group(g, n).is_some() {
            return true;
        }
        n.is_default_domain()
            && n.outputs().len() == 1
            && (half_projection::is_product(g, n)
                || packed_convolution(g, n)
                || projection_view(g, n)
                || half_attention::is_half(g, n)
                || (n.op_type == "Transpose" && half_layout::permutation(g, n).is_some())
                || half_layer::epsilon(g, n).is_some()
                || (matches!(n.op_type.as_str(), "SwiGLU" | "GeGLU")
                    && math29::parse(g, n, g.effective_opset(n).unwrap_or(0)).is_some())
                || (n.op_type == "Add"
                    && crate::elementwise::narrow_add_ports(
                        n,
                        g,
                        g.effective_opset(n).unwrap_or(0),
                    )
                    .is_some()))
            && admits_source_node(g, n, &matcher, &|| true)
    };
    for &sink in order.iter().rev() {
        if visited.contains(&sink) || g.node(sink).op_type == "Shape" || !eligible(sink) {
            continue;
        }
        let mut members = HashSet::from([sink]);
        let mut stack = vec![sink];
        while let Some(id) = stack.pop() {
            for v in g.node(id).input_values() {
                if !g.value(v).is_graph_output()
                    && let Some(p) = g.value(v).producer()
                    && g.uses(v).iter().all(|(user, _)| members.contains(user))
                    && !visited.contains(&p)
                    && eligible(p)
                    && members.insert(p)
                {
                    stack.push(p);
                }
            }
        }
        // Private producers have no consumers outside this group. Visit them
        // only once even if the extracted graph fails admission.
        visited.extend(members.iter().copied());
        if let Some(x) = sibling_input(g, &members) {
            let index = *siblings.entry(x).or_insert(regions.len());
            if let Some(group) = regions.get_mut(index) {
                group.extend(members);
                continue;
            }
        } else if members.len() < 2
            || !members.iter().any(|&id| {
                half_projection::is_product(g, g.node(id)) || packed_convolution(g, g.node(id))
            })
        {
            continue;
        }
        regions.push(members);
    }
    regions
        .into_iter()
        .filter(|members| members.len() >= 2)
        .filter_map(|members| {
            let mut nodes = members.iter().copied().collect::<Vec<_>>();
            nodes.sort_unstable_by_key(|id| positions[id]);
            extract(g, nodes, &members)
        })
        .collect()
}

// Branches fed by a common matrix and source parameters are independent.
// Requiring every other external operand to be a graph source prevents
// creating a cycle across a later branch's computed weight or bias.
fn sibling_input(g: &Graph, members: &HashSet<NodeId>) -> Option<ValueId> {
    if members.len() > 2 {
        return None;
    }
    let mut products = members
        .iter()
        .map(|&id| g.node(id))
        .filter(|n| n.op_type != "Add");
    let product = products.next()?;
    if products.next().is_some() || !half_projection::is_product(g, product) {
        return None;
    }
    let x = product.inputs()[0]?;
    if g.value(x).tensor_shape()?.len() != 2
        || g.uses(x).len() < 2
        || g.value(x).producer().is_some_and(|p| members.contains(&p))
    {
        return None;
    }
    for &id in members {
        for input in g.node(id).input_values() {
            if input != x
                && g.value(input)
                    .producer()
                    .is_some_and(|p| !members.contains(&p))
            {
                return None;
            }
        }
    }
    Some(x)
}

fn plan(g: &Graph, order: &[NodeId]) -> Option<(Vec<NodeId>, Node)> {
    if !has_gpu_compute(g) || !admits_source_on_backend(g, || true) {
        return None;
    }
    // Only hoist producer-closed chains. A runtime-sized result blocks every
    // descendant, even when the consumer has an apparently static output.
    let mut blocked = HashSet::new();
    let mut downstream = HashSet::new();
    let mut chained = false;
    let mut members = HashSet::new();
    for &id in order {
        let n = g.node(id);
        if runtime_parameter(g, n).is_some()
            || n.input_values()
                .any(|v| g.value(v).producer().is_some_and(|p| blocked.contains(&p)))
        {
            blocked.insert(id);
            continue;
        }
        let follows_product = n.input_values().any(|v| {
            g.value(v)
                .producer()
                .is_some_and(|p| downstream.contains(&p))
        });
        if follows_product {
            downstream.insert(id);
        }
        if n.is_default_domain() && matches!(n.op_type.as_str(), "Attention" | "Gemm" | "MatMul") {
            chained |= follows_product;
            downstream.insert(id);
            members.insert(id);
        }
    }
    if !chained {
        return after_views(g, order, blocked);
    }
    for &id in order.iter().rev() {
        if members.contains(&id) {
            members.extend(
                g.node(id)
                    .input_values()
                    .filter_map(|v| g.value(v).producer()),
            );
        }
    }
    extract_members(g, order, &members)
}

fn extract_members(
    g: &Graph,
    order: &[NodeId],
    members: &HashSet<NodeId>,
) -> Option<(Vec<NodeId>, Node)> {
    extract(
        g,
        order
            .iter()
            .copied()
            .filter(|v| members.contains(v))
            .collect(),
        members,
    )
}

// A value-sized view has a concrete extent once its kernel has run.
// Compile dependent projections against those resolved inputs. Leave terminal
// concatenations outside so growing histories do not specialize the region.
fn after_views(
    g: &Graph,
    order: &[NodeId],
    mut members: HashSet<NodeId>,
) -> Option<(Vec<NodeId>, Node)> {
    let mut projected = HashSet::new();
    let mut chained = false;
    for &id in order {
        if !members.contains(&id) {
            continue;
        }
        let node = g.node(id);
        let producers = || node.input_values().filter_map(|v| g.value(v).producer());
        if runtime_parameter(g, node).is_some() {
            // A second cut downstream of a member could introduce a cycle.
            if producers().any(|p| members.contains(&p)) {
                return None;
            }
            members.remove(&id);
            continue;
        }
        if node.op_type == "Concat" && node.output_values().all(|v| g.consumers(v).is_empty()) {
            members.remove(&id);
            continue;
        }
        if !node.is_default_domain()
            || !matches!(
                node.op_type.as_str(),
                "Concat"
                    | "Gemm"
                    | "MatMul"
                    | "Cast"
                    | "RMSNormalization"
                    | "Reshape"
                    | "Transpose"
                    | "RotaryEmbedding"
                    | "Add"
                    | "Mul"
                    | "SwiGLU"
            )
        {
            return None;
        }
        let follows = producers().any(|p| projected.contains(&p));
        let product = matches!(node.op_type.as_str(), "Gemm" | "MatMul");
        chained |= product && follows;
        if product || follows {
            projected.insert(id);
        }
    }
    if !chained {
        return None;
    }
    // Include private pointwise adjustments of projection and norm weights.
    // Keeping the source leaves as graph inputs also preserves residency.
    for &id in order.iter().rev() {
        let n = g.node(id);
        if n.is_default_domain()
            && matches!(n.op_type.as_str(), "Add" | "Mul")
            && n.input_values().all(|v| {
                g.value(v)
                    .producer()
                    .is_none_or(|p| g.node(p).op_type == "Constant")
            })
            && n.output_values().all(|v| {
                !g.outputs().contains(&v)
                    && !g.consumers(v).is_empty()
                    && g.consumers(v).iter().all(|p| members.contains(p))
            })
        {
            members.insert(id);
        }
    }
    extract_members(g, order, &members)
}

// Restrict the score path to packed projections, layout operations and
// pointwise work, and the result path to probabilities and index selection.
// Value-dependent shape parameters and unsupported payloads stay outside.
fn selection_op(g: &Graph, n: &Node, upstream: bool) -> bool {
    if !n.is_default_domain() || runtime_parameter(g, n).is_some() {
        return false;
    }
    let data = || n.input_values().next().map(|v| g.value(v).dtype());
    match n.op_type.as_str() {
        "Gather" => {
            matches!(
                data(),
                Some(DataType::Float32 | DataType::Int64 | DataType::Float16 | DataType::BFloat16)
            ) && matches!(n.inputs(),[Some(_),Some(i)] if g.value(*i).dtype()==DataType::Int64)
        }
        "GatherElements" => {
            !upstream
                && matches!(data(), Some(DataType::Float32 | DataType::Int64))
                && matches!(n.inputs(),[Some(_),Some(i)] if g.value(*i).dtype()==DataType::Int64)
        }
        "Cast" | "Where" => true,
        "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "Equal" => {
            matches!(data(), Some(DataType::Float32 | DataType::Int64))
        }
        "Div" | "Mul" | "Sub" => data() == Some(DataType::Float32),
        "Add" | "Gemm" | "Reshape" => upstream,
        "Softmax" | "CumSum" | "CumProd" | "ArgMax" | "ArgMin" => {
            !upstream && data() == Some(DataType::Float32)
        }
        _ => false,
    }
}

// Contract at the TopK position. Private ancestors have no outside uses,
// and every new boundary input must be available before that position.
// This excludes cycles through a runtime-sized view or another selection.
fn selection(
    g: &Graph,
    root: NodeId,
    positions: &HashMap<NodeId, usize>,
    claimed: &HashSet<NodeId>,
) -> Option<(Vec<NodeId>, Node)> {
    let top = g.node(root);
    let [Some(scores), Some(k)] = top.inputs() else {
        return None;
    };
    let shape = g.value(*scores).tensor_shape()?;
    let spec = crate::top_k::TopK::parse(top, g.effective_opset(top)?, shape.len())?;
    let [width]: [i64; 1] = constant_i64(g, top, 1).ok()?.as_slice().try_into().ok()?;
    let width = usize::try_from(width).ok()?;
    let [Some(values), Some(indices)] = top.outputs() else {
        return None;
    };
    if g.value(*values).dtype() != DataType::Float32
        || g.value(*indices).dtype() != DataType::Int64
        || !spec.last_axis()
        || !g.is_constant_initializer(*k)
        || width == 0
        || shape.last()?.as_static().is_some_and(|n| n < width)
        || g.value(*scores).dtype() != DataType::Float32
    {
        return None;
    }
    let before = |v| {
        g.value(v)
            .producer()
            .is_none_or(|p| positions[&p] < positions[&root])
    };
    let mut members = HashSet::from([root]);
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        for pred in g
            .node(id)
            .input_values()
            .filter_map(|v| g.value(v).producer())
        {
            let n = g.node(pred);
            if !claimed.contains(&pred)
                && selection_op(g, n, true)
                && n.output_values().all(|v| {
                    !g.outputs().contains(&v) && g.consumers(v).iter().all(|c| members.contains(c))
                })
                && members.insert(pred)
            {
                pending.push(pred);
            }
        }
    }
    pending.push(root);
    while let Some(id) = pending.pop() {
        for next in g.node(id).output_values().flat_map(|v| g.consumers(v)) {
            let n = g.node(next);
            if claimed.contains(&next) || members.contains(&next) || !selection_op(g, n, false) {
                continue;
            }
            let mut leaves = Vec::new();
            let closed = n.input_values().all(|v| {
                if before(v) {
                    return true;
                }
                let Some(p) = g.value(v).producer() else {
                    return false;
                };
                if members.contains(&p) {
                    return true;
                }
                let leaf = g.node(p);
                if !claimed.contains(&p)
                    && leaf.op_type == "Gather"
                    && selection_op(g, leaf, true)
                    && !g.outputs().contains(&v)
                    && g.consumers(v) == [next]
                    && leaf.input_values().all(before)
                {
                    leaves.push(p);
                    return true;
                }
                false
            });
            if closed {
                members.extend(leaves);
                members.insert(next);
                pending.push(next);
            }
        }
    }
    if members.len() < 2 {
        return None;
    }
    let mut nodes = members.iter().copied().collect::<Vec<_>>();
    nodes.sort_unstable_by_key(|id| positions[id]);
    extract(g, nodes, &members)
}

fn extract(
    g: &Graph,
    nodes: Vec<NodeId>,
    members: &HashSet<NodeId>,
) -> Option<(Vec<NodeId>, Node)> {
    let mut boundary = BTreeSet::new();
    let mut outputs = Vec::new();
    for &id in &nodes {
        let n = g.node(id);
        boundary.extend(
            n.input_values()
                .filter(|&x| !g.value(x).producer().is_some_and(|p| members.contains(&p))),
        );
        outputs.extend(n.output_values().filter(|&y| {
            g.outputs().contains(&y) || g.consumers(y).iter().any(|c| !members.contains(c))
        }));
    }
    if outputs.is_empty() {
        return None;
    }
    let boundary = boundary.into_iter().collect::<Vec<_>>();
    let mut inner = g.isolate_region(&nodes, &boundary, &outputs).ok()?;
    let inputs = boundary
        .into_iter()
        .filter(|&v| {
            !g.is_constant_initializer(v) || !matches!(g.initializer(v), Some(WeightRef::Inline(_)))
        })
        .collect::<Vec<_>>();
    inner.set_inputs(inputs.clone());
    for &id in &inputs {
        inner.remove_initializer(id);
    }
    if !admits_source_on_backend(&inner, || true) || !allows_graph_grouping(&inner) {
        return None;
    }
    let mut n = Node::new(
        *nodes.last()?,
        OP,
        inputs.into_iter().map(Some).collect(),
        outputs,
    );
    n.set_domain(crate::drift::DRIFT_DOMAIN);
    n.version = Some(1);
    n.attributes
        .insert("body".into(), nxrt_ir::Attribute::Graph(Box::new(inner)));
    crate::drift::rewrite::dense_call(g, &n, OP).then_some((nodes, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::static_shape;

    // The side branch must force a partition even as Drift gains operators.
    fn outside_graph(g: &mut Graph, id: NodeId, input: ValueId, output: ValueId) {
        g.set_opset_import("test.external", 1);
        let mut node = Node::new(id, "Boundary", vec![Some(input)], vec![output]);
        node.set_domain("test.external");
        g.insert_node(node);
    }

    fn index(g: &mut Graph, value: i64, dims: Vec<usize>) -> ValueId {
        let id = g.create_value(DataType::Int64, static_shape(dims.clone()));
        let data =
            nxrt_ir::TensorData::from_raw(DataType::Int64, dims, value.to_le_bytes().to_vec());
        g.set_initializer(id, WeightRef::Inline(data.into()));
        id
    }

    #[test]
    fn projection_views_keep_only_private_shapes() {
        for exposed in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [x, y, out] =
                std::array::from_fn(|_| g.create_value(DataType::Float16, static_shape([2, 32])));
            let w = g.create_value(DataType::Float16, static_shape([32, 32]));
            let flat = g.create_value(DataType::Float16, static_shape([64]));
            let dims = g.create_value(DataType::Int64, static_shape([2]));
            let target = index(&mut g, -1, vec![1]);
            g.set_inputs(vec![x, w]);
            for (id, name, inputs, result) in [
                (0, "Gemm", vec![x, w], y),
                (1, "Shape", vec![y], dims),
                (2, "Reshape", vec![y, target], flat),
                (3, "Reshape", vec![flat, dims], out),
            ] {
                g.insert_node(Node::new(
                    NodeId(id),
                    name,
                    inputs.into_iter().map(Some).collect(),
                    vec![result],
                ));
            }
            g.set_outputs(if exposed { vec![out, dims] } else { vec![out] });
            let order = g.topological_order().unwrap();
            let positions = order
                .iter()
                .copied()
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect();
            let groups = projection_regions(&g, &order, &positions);
            if exposed {
                assert!(groups.is_empty());
            } else {
                assert_eq!(groups.len(), 1);
                assert_eq!(groups[0].0.len(), 4);
                assert_eq!(groups[0].1.output_values().collect::<Vec<_>>(), vec![out]);
            }
        }
    }

    #[test]
    fn projection_siblings_require_independent_parameters() {
        for computed in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let dtype = DataType::Float16;
            let [x, a, y, side, b, z] =
                std::array::from_fn(|_| g.create_value(dtype, static_shape([2, 32])));
            let [w1, w2] = std::array::from_fn(|_| g.create_value(dtype, static_shape([32, 32])));
            let bias = g.create_value(dtype, static_shape([32]));
            g.set_inputs(vec![x, w1, w2, bias]);
            for (id, name, inputs, out) in [
                (0, "Gemm", vec![x, w1], a),
                (1, "Add", vec![a, bias], y),
                (3, "Gemm", vec![x, w2], b),
                (4, "Add", vec![b, if computed { side } else { bias }], z),
            ] {
                g.insert_node(Node::new(
                    NodeId(id),
                    name,
                    inputs.into_iter().map(Some).collect(),
                    vec![out],
                ));
            }
            outside_graph(&mut g, NodeId(2), y, side);
            g.set_outputs(vec![side, z]);
            Fuse.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            g.topological_order().unwrap();
            assert_eq!(g.outputs(), &[side, z]);
            let groups = g
                .nodes()
                .values()
                .filter_map(|n| body(&g, n))
                .collect::<Vec<_>>();
            assert_eq!(groups.len(), if computed { 2 } else { 1 });
            if !computed {
                assert_eq!(groups[0].num_nodes(), 4);
                assert!(groups[0].outputs().contains(&y));
                assert!(groups[0].outputs().contains(&z));
            }
        }
    }

    #[test]
    fn gated_projection_keeps_exposed_slice_and_its_producer() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for op in ["GeGLU", "SwiGLU"] {
                for visible in [false, true] {
                    let mut g = Graph::new();
                    g.set_opset_import("", 29);
                    let [x, gate, up, product, y, side] =
                        std::array::from_fn(|_| g.create_value(dtype, static_shape([3, 32])));
                    let w = g.create_value(dtype, static_shape([32, 64]));
                    let out = g.create_value(dtype, static_shape([32, 32]));
                    let both = g.create_value(dtype, static_shape([3, 64]));
                    g.set_inputs(vec![x, w, out]);
                    let [zero, mid, end, axis] = [0, 32, 64, -1].map(|v| index(&mut g, v, vec![1]));
                    for (i, (name, inputs, output)) in [
                        ("Gemm", vec![x, w], both),
                        ("Slice", vec![both, zero, mid, axis], gate),
                        ("Slice", vec![both, mid, end, axis], up),
                        (op, vec![gate, up], product),
                        ("Gemm", vec![product, out], y),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        g.insert_node(Node::new(
                            NodeId(i as _),
                            name,
                            inputs.into_iter().map(Some).collect(),
                            vec![output],
                        ));
                    }
                    outside_graph(&mut g, NodeId(5), x, side);
                    let outputs = if visible {
                        vec![y, side, gate]
                    } else {
                        vec![y, side]
                    };
                    g.set_outputs(outputs.clone());
                    Fuse.run(&mut g, &PassContext::new()).unwrap();
                    g.validate().unwrap();
                    assert_eq!(g.outputs(), outputs);
                    let mut regions = g.nodes().values().filter_map(|n| body(&g, n));
                    let inner = regions.next().unwrap();
                    inner.validate().unwrap();
                    assert!(regions.next().is_none());
                    assert_eq!(inner.inputs().contains(&gate), visible);
                    assert_eq!(inner.inputs().contains(&both), visible);
                    assert_eq!(inner.num_nodes(), if visible { 3 } else { 5 });
                }
            }
        }
    }

    #[test]
    fn private_projections_preserve_visible_and_shared_branches() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for (mixed, visible, shared) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, false, true),
            ] {
                let mut g = Graph::new();
                g.set_opset_import("", 29);
                let [x, norm, q, k, v, attn, proj, sum] =
                    std::array::from_fn(|_| g.create_value(dtype, static_shape([1, 16, 32])));
                let [raw, y] =
                    std::array::from_fn(|_| g.create_value(dtype, static_shape([1, 32, 16])));
                let [wq, wk, wv, wo] =
                    std::array::from_fn(|_| g.create_value(dtype, static_shape([32, 32])));
                let bias = g.create_value(dtype, static_shape([32]));
                let scale = g.create_value(dtype, static_shape([32]));
                g.set_inputs(vec![raw, wq, wk, wv, wo, bias, scale]);
                for (i, op, inputs, out) in [
                    (8, "Transpose", vec![raw], x),
                    (7, "LayerNormalization", vec![x, scale], norm),
                    (0, "Gemm", vec![norm, wq], q),
                    (1, "Gemm", vec![norm, wk], k),
                    (2, "Gemm", vec![norm, wv], v),
                    (3, "Attention", vec![q, k, v], attn),
                    (4, "Gemm", vec![attn, wo], proj),
                    (5, "Add", vec![proj, bias], sum),
                    (9, "Transpose", vec![sum], y),
                ] {
                    let mut node = Node::new(
                        NodeId(i),
                        op,
                        inputs.into_iter().map(Some).collect(),
                        vec![out],
                    );
                    if op == "Transpose" {
                        node.attributes
                            .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 2, 1]));
                    }
                    if op == "Attention" {
                        for name in ["q_num_heads", "kv_num_heads"] {
                            node.attributes
                                .insert(name.into(), nxrt_ir::Attribute::Int(4));
                        }
                    }
                    g.insert_node(node);
                }
                let mut outputs = vec![y];
                if mixed {
                    let branch = if shared { q } else { raw };
                    let side =
                        g.create_value(dtype, g.value(branch).tensor_shape().unwrap().clone());
                    outside_graph(&mut g, NodeId(6), branch, side);
                    outputs.push(side);
                }
                if visible {
                    outputs.push(q);
                }
                g.set_outputs(outputs.clone());
                Fuse.run(&mut g, &PassContext::new()).unwrap();
                g.validate().unwrap();
                assert_eq!(g.outputs(), outputs);
                let mut regions = g.nodes().values().filter_map(|n| body(&g, n));
                if !mixed {
                    assert!(regions.next().is_none());
                    continue;
                }
                let inner = regions.next().unwrap();
                inner.validate().unwrap();
                assert!(regions.next().is_none());
                assert_eq!(inner.outputs(), &[y]);
                assert_eq!(inner.inputs().contains(&q), visible || shared);
                assert_eq!(inner.inputs().contains(&norm), visible || shared);
                assert_eq!(inner.inputs().contains(&raw), !visible && !shared);
                assert_eq!(inner.num_nodes(), if visible || shared { 6 } else { 9 });
            }
        }
    }

    #[test]
    fn static_segments_keep_row_selection_and_its_boolean_mask_outside() {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, w, y, z] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([2, 2])));
        let mask = g.create_value(DataType::Bool, static_shape([2, 2]));
        let symbol = g.create_symbol(None);
        let rows = g.create_value(
            DataType::Int64,
            vec![nxrt_ir::Dim::Static(2), nxrt_ir::Dim::Symbolic(symbol)],
        );
        // A runtime-sized view after compaction must not block the prefix.
        let dims = g.create_value(DataType::Int64, static_shape([1]));
        let flat_symbol = g.create_symbol(None);
        let flat = g.create_value(DataType::Int64, vec![nxrt_ir::Dim::Symbolic(flat_symbol)]);
        g.set_inputs(vec![x, w, dims]);
        g.set_outputs(vec![flat, z]);
        for (i, (op, inputs, out)) in [
            ("MatMul", vec![x, w], y),
            ("Relu", vec![y], z),
            ("Equal", vec![z, x], mask),
            ("NonZero", vec![mask], rows),
            ("Reshape", vec![rows, dims], flat),
        ]
        .into_iter()
        .enumerate()
        {
            g.insert_node(Node::new(
                NodeId(i as u32),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![out],
            ));
        }
        Fuse.run(&mut g, &PassContext::new()).unwrap();
        g.validate().unwrap();
        let region = g.nodes().values().find_map(|n| body(&g, n)).unwrap();
        assert_eq!(region.num_nodes(), 2);
        assert_eq!(region.outputs(), &[z]);
        assert!(g.nodes().values().any(|n| n.op_type == "NonZero"));
        assert!(g.nodes().values().any(|n| n.op_type == "Equal"));
    }

    #[test]
    fn selection_normalizes_rows_beside_a_control_output() {
        for control in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_value(DataType::Float32, static_shape([2, 5]));
            let [values, prob, scan, normalized] =
                std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([2, 3])));
            let indices = g.create_value(DataType::Int64, static_shape([2, 3]));
            let rank = g.create_value(DataType::Int64, static_shape([2, 1]));
            let mass = g.create_value(DataType::Float32, static_shape([2, 1]));
            let k = index(&mut g, 3, vec![1]);
            let dim = index(&mut g, -1, vec![]);
            g.set_inputs(vec![x]);
            g.set_outputs(vec![indices, normalized]);
            for (i, op, inputs, outputs) in [
                (0, "TopK", vec![x, k], vec![values, indices]),
                (1, "Softmax", vec![values], vec![prob]),
                (2, "CumSum", vec![prob, dim], vec![scan]),
                (3, "ArgMax", vec![prob], vec![rank]),
                (4, "GatherElements", vec![scan, rank], vec![mass]),
                (5, "Div", vec![prob, mass], vec![normalized]),
            ] {
                let mut n = Node::new(
                    NodeId(i),
                    op,
                    inputs.into_iter().map(Some).collect(),
                    outputs,
                );
                if matches!(op, "ArgMax" | "GatherElements") {
                    n.attributes
                        .insert("axis".into(), nxrt_ir::Attribute::Int(1));
                }
                g.insert_node(n);
            }
            if control {
                let done = g.create_value(DataType::Bool, static_shape([2, 5]));
                g.insert_node(Node::new(
                    NodeId(6),
                    "Equal",
                    vec![Some(x), Some(x)],
                    vec![done],
                ));
                g.add_output(done);
            }
            Fuse.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            let inner = g.nodes().values().find_map(|n| body(&g, n));
            assert_eq!(inner.is_some(), control);
            if let Some(inner) = inner {
                inner.validate().unwrap();
                assert_eq!(inner.num_nodes(), 6);
                assert_eq!(inner.outputs(), &[indices, normalized]);
                assert_eq!(g.num_nodes(), 2);
            }
        }
    }

    #[test]
    fn selection_keeps_shared_scores_and_runtime_slice_outside() {
        for (axis, dynamic_k, expected) in [(-1, false, true), (0, false, false), (-1, true, false)]
        {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_value(DataType::Float32, static_shape([4, 5]));
            let scale = g.create_value(DataType::Float32, static_shape([]));
            let scaled = g.create_value(DataType::Float32, static_shape([4, 5]));
            let [values, prob, scan, tail, merged] =
                std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([4, 3])));
            let indices = g.create_value(DataType::Int64, static_shape([4, 3]));
            let start = g.create_value(DataType::Int64, static_shape([1]));
            let end = index(&mut g, 4, vec![1]);
            let k = index(&mut g, 3, vec![1]);
            let dim = index(&mut g, -1, vec![]);
            g.set_inputs(vec![x, scale, start]);
            if dynamic_k {
                g.remove_initializer(k);
                g.add_input(k);
            }
            g.set_outputs(vec![scaled, indices, scan, merged]);
            for (i, op, inputs, outputs) in [
                (0, "Mul", vec![x, scale], vec![scaled]),
                (1, "TopK", vec![scaled, k], vec![values, indices]),
                (2, "Softmax", vec![values], vec![prob]),
                (3, "CumSum", vec![prob, dim], vec![scan]),
                (4, "Slice", vec![scan, start, end], vec![tail]),
                (5, "Mul", vec![scan, tail], vec![merged]),
            ] {
                let mut n = Node::new(
                    NodeId(i),
                    op,
                    inputs.into_iter().map(Some).collect(),
                    outputs,
                );
                if op == "TopK" {
                    n.attributes
                        .insert("axis".into(), nxrt_ir::Attribute::Int(axis));
                }
                g.insert_node(n);
            }
            Fuse.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            let inner = g.nodes().values().find_map(|n| body(&g, n));
            assert_eq!(inner.is_some(), expected);
            if let Some(inner) = inner {
                inner.validate().unwrap();
                assert_eq!(inner.inputs(), &[scaled]);
                assert_eq!(inner.outputs(), &[indices, scan]);
                assert_eq!(inner.num_nodes(), 3);
                assert!(inner.is_constant_initializer(k));
                assert!(inner.is_constant_initializer(dim));
                assert_eq!(g.num_nodes(), 4);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn floating_scans_emit_one_shader_with_static_axis() -> anyhow::Result<()> {
        for name in ["CumSum", "CumProd"] {
            for axis in [-1, 1] {
                let mut g = Graph::new();
                g.set_opset_import("", 29);
                let [x, y] = std::array::from_fn(|_| {
                    g.create_value(DataType::Float32, static_shape([2, 1, 5]))
                });
                let dim = index(&mut g, axis, vec![]);
                g.set_inputs(vec![x]);
                g.set_outputs(vec![y]);
                g.insert_node(Node::new(
                    NodeId(0),
                    name,
                    vec![Some(x), Some(dim)],
                    vec![y],
                ));
                crate::drift::tests::assert_single_shader(&g)?;
                g.remove_initializer(dim);
                g.add_input(dim);
                assert!(graph_reduction(&g, g.node(NodeId(0))).is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn projections_after_runtime_views_exclude_history_and_respect_later_cuts() {
        for nested in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [x, history, w, bias, view, first, adjusted, second, next] =
                std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([4, 4])));
            let result = g.create_value(DataType::Float32, static_shape([8, 4]));
            let [start, end] =
                std::array::from_fn(|_| g.create_value(DataType::Int64, static_shape([1])));
            g.set_inputs(vec![x, history, w, bias, start, end]);
            g.set_outputs(vec![result]);
            for (id, op, inputs, out) in [
                (0, "Slice", vec![x, start, end], view),
                (1, "MatMul", vec![view, w], first),
                (2, "Add", vec![w, bias], adjusted),
                (3, "MatMul", vec![first, adjusted], second),
                (
                    4,
                    "Slice",
                    vec![if nested { second } else { history }, start, end],
                    next,
                ),
                (5, "Concat", vec![next, second], result),
            ] {
                let mut node = Node::new(
                    NodeId(id),
                    op,
                    inputs.into_iter().map(Some).collect(),
                    vec![out],
                );
                if op == "Concat" {
                    node.attributes
                        .insert("axis".into(), nxrt_ir::Attribute::Int(0));
                }
                g.insert_node(node);
            }
            Fuse.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            let region = g.nodes().values().find_map(|n| body(&g, n));
            if nested {
                assert!(region.is_none());
            } else {
                let region = region.unwrap();
                region.validate().unwrap();
                assert_eq!(region.inputs(), &[w, bias, view]);
                assert_eq!(region.outputs(), &[second]);
                assert_eq!(region.num_nodes(), 3);
                assert_eq!(g.num_nodes(), 4);
            }
        }
    }

    fn slice_chain(chained: bool, visible: bool) -> (Graph, ValueId) {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, w, p, q, r, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([4, 4])));
        let [a, b] = std::array::from_fn(|_| g.create_value(DataType::Int64, static_shape([1])));
        g.set_inputs(vec![x, w, a, b]);
        g.set_outputs(if visible { vec![p, y] } else { vec![y] });
        for (id, op, inputs, out) in [
            (0, "MatMul", vec![x, w], p),
            (1, "MatMul", vec![if chained { p } else { x }, w], q),
            (2, "Slice", vec![q, a, b], r),
            (3, "MatMul", vec![r, w], y),
        ] {
            g.insert_node(Node::new(
                NodeId(id),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![out],
            ));
        }
        (g, q)
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_reloaded_prefix_binds_formal_inputs_by_position() -> anyhow::Result<()> {
        let (mut g, _) = slice_chain(true, false);
        crate::drift::rewrite::controlled(&Fuse, &mut g);
        let g = crate::drift::rewrite::reload(g);
        let n = g.nodes().values().find(|n| n.op_type == OP).unwrap();
        let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let Some(crate::registry::GraphOp::Prefix(inner)) =
            crate::registry::GraphOp::resolve(&g, n, 1, || &backend)
        else {
            anyhow::bail!("ComputePrefix lost graph kernel admission after reload");
        };
        let x = std::array::from_fn::<_, 16, _>(|i| i as f32 - 8.);
        let w = std::array::from_fn::<_, 16, _>(|i| if i % 5 == 0 { 2. } else { 0. });
        let y = super::super::tests::run_static_metal(&inner, &[&x, &w])?;
        assert_eq!(y, x.map(|v| v * 4.));
        Ok(())
    }

    #[test]
    fn only_chain_before_value_sized_slice_is_hoisted() {
        for chained in [false, true] {
            let (mut g, q) = slice_chain(chained, true);
            let [x, w, _, _] = *g.inputs() else { panic!() };
            let [p, y] = *g.outputs() else { panic!() };
            if chained {
                crate::drift::rewrite::controlled(&Fuse, &mut g);
            } else {
                Fuse.run(&mut g, &PassContext::new()).unwrap();
            }
            g.validate().unwrap();
            assert_eq!(g.outputs(), &[p, y]);
            assert_eq!(g.num_nodes(), if chained { 3 } else { 4 });
            if chained {
                let n = g.nodes().values().find(|n| n.op_type == OP).unwrap();
                let inner = body(&g, n).unwrap();
                inner.validate().unwrap();
                assert_eq!(inner.inputs(), &[x, w]);
                assert_eq!(inner.outputs(), &[p, q]);
                assert_eq!(inner.num_nodes(), 2);
                let mut fake = Node::new(NodeId(1), OP, vec![Some(x), Some(w)], vec![p, q]);
                fake.set_domain(crate::drift::DRIFT_DOMAIN);
                assert!(body(&g, &fake).is_none());
                let loaded = crate::drift::rewrite::reload(g);
                let call = loaded.nodes().values().find(|n| n.op_type == OP).unwrap();
                let decoded = body(&loaded, call).unwrap();
                assert_eq!(decoded.num_nodes(), 2);
                assert_eq!(decoded.outputs().len(), 2);
                let mut missing = call.clone();
                missing.set_inputs(vec![]);
                assert!(body(&loaded, &missing).is_none());
            }
        }
    }
}
