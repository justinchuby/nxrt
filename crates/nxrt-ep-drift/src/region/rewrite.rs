use super::*;

/// With optional region formation disabled the private Equal + Where
/// still has four positional ports, including repeated input values.
pub(in super::super) struct CompareSelect {
    pub(super) output: [i32; 4],
    pub(super) shape: Vec<usize>,
}

impl CompareSelect {
    pub(in super::super) fn decode(graph: &Graph, node: &Node) -> Option<Self> {
        let op = instruction(graph, node)?;
        if op.op != COMPARE_SELECT_CODE {
            return None;
        }
        let shape = as_static_shape(
            graph
                .try_value(node.output_values().next()?)?
                .tensor_shape()?,
        )?;
        Some(Self {
            output: op.output,
            shape,
        })
    }

    pub(in super::super) fn prepare(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let dimensions = shapes
            .iter()
            .map(|shape| expand_bhwc(shape).map(RegionInput::float))
            .collect::<Option<Vec<_>>>()
            .filter(|ports| ports.len() == 4)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift CompareSelect needs four static FP32 inputs, got {shapes:?}"
                ))
            })?;
        Ok(Box::new(RegionKernel {
            backend: Arc::clone(backend),
            dimensions,
            instructions: vec![RegionNode {
                node: DriftNode {
                    op: COMPARE_SELECT_CODE,
                    left: 0,
                    right: 1,
                },
                output: self.output,
                geometry: [2, 3, 0, 0, 0, 0, 0, 0],
            }],
            output_shapes: vec![self.shape],
            output_slots: vec![4],
            input_shapes: shapes.to_vec(),
            constants: vec![false; 4],
            compiled: Mutex::new(None),
        }))
    }
}

pub(in super::super) fn cast_view_shape(graph: &Graph, node: &Node) -> Option<Vec<usize>> {
    if !crate::drift::rewrite::dense_call(graph, node, CAST_VIEW) || !node.attributes.is_empty() {
        return None;
    }
    let ([Some(x)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let (x, y) = (graph.try_value(*x)?, graph.try_value(*y)?);
    if x.dtype() != DataType::Int64 || y.dtype() != DataType::Float32 {
        return None;
    }
    let input = as_static_shape(x.tensor_shape()?)?;
    let output = as_static_shape(y.tensor_shape()?)?;
    super::super::cast_elements(std::slice::from_ref(&input))?;
    // Unsqueeze may only insert unit axes. Reject a same-size permutation.
    let mut remaining = input.iter().peekable();
    (output
        .iter()
        .all(|d| remaining.next_if_eq(&d).is_some() || *d == 1)
        && remaining.next().is_none())
    .then_some(output)
}

pub(in super::super) struct FuseCastViews;

impl OptimizationPass for FuseCastViews {
    fn name(&self) -> &str {
        "MLDriftFuseCastViews"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let groups: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|cast| {
                if !super::super::is_f32_cast(cast, graph.effective_opset(cast)?)
                    || cast.has_runtime_artifact()
                {
                    return None;
                }
                let intermediate = cast.input_values().next()?;
                let metadata = graph.try_value(intermediate)?;
                let id = metadata.producer()?;
                if metadata.dtype() != DataType::Int64
                    || metadata.is_graph_output()
                    || captured.contains(&intermediate)
                    || graph.consumers(intermediate) != [cast.id()]
                {
                    return None;
                }
                let view = graph.node(id);
                let Some(layout @ WordLayout::Unsqueeze) =
                    WordLayout::for_node(view, graph.effective_opset(view)?)
                else {
                    return None;
                };
                let [Some(data), Some(axes)] = view.inputs() else {
                    return None;
                };
                let data_info = graph.try_value(*data)?;
                let output_id = cast.output_values().next()?;
                let output_info = graph.try_value(output_id)?;
                if data_info.dtype() != DataType::Int64 || output_info.dtype() != DataType::Float32
                {
                    return None;
                }
                let shape = as_static_shape(data_info.tensor_shape()?)?;
                let expected = layout.output_shape(&shape, &constant_i64(graph, *axes)?)?;
                if as_static_shape(metadata.tensor_shape()?)? != expected
                    || as_static_shape(output_info.tensor_shape()?)? != expected
                {
                    return None;
                }
                let mut fused = Node::new(cast.id(), CAST_VIEW, vec![Some(*data)], vec![output_id]);
                fused.set_domain(DOMAIN);
                fused.version = Some(1);
                fused.name.clone_from(&cast.name);
                cast_view_shape(graph, &fused)?;
                Some((vec![id, cast.id()], fused))
            })
            .collect();
        crate::drift::rewrite::install(graph, groups)?;
        Ok(())
    }
}

pub(in super::super) struct FuseCompareSelect;

impl OptimizationPass for FuseCompareSelect {
    fn name(&self) -> &str {
        "MLDriftFuseCompareSelect"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let groups: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|select| {
                if SelectOp::for_node(select, graph.effective_opset(select)?)? != SelectOp::Where
                    || select.has_runtime_artifact()
                {
                    return None;
                }
                let [Some(condition), Some(t), Some(f)] = select.inputs() else {
                    return None;
                };
                let metadata = graph.try_value(*condition)?;
                let compare = graph.node(metadata.producer()?);
                if metadata.dtype() != DataType::Bool
                    || metadata.is_graph_output()
                    || captured.contains(condition)
                    || graph.consumers(*condition) != [select.id()]
                    || SelectOp::for_node(compare, graph.effective_opset(compare)?)?
                        != SelectOp::Equal
                    || compare.has_runtime_artifact()
                {
                    return None;
                }
                let [Some(a), Some(b)] = compare.inputs() else {
                    return None;
                };
                let mut fused = Node::new(
                    select.id(),
                    COMPARE_SELECT,
                    vec![Some(*a), Some(*b), Some(*t), Some(*f)],
                    select.output_values().collect(),
                );
                fused.set_domain(DOMAIN);
                fused.version = Some(1);
                fused.name.clone_from(&select.name);
                let op = instruction(graph, &fused)?;
                // An isolated compact pair already runs in Drift's host
                // predicate kernels. Keep connected work eligible for a
                // larger region to avoid a device round trip.
                let out = fused.output_values().next()?;
                if super::super::select::compact_predicate(
                    op.output
                        .iter()
                        .try_fold(1usize, |n, &d| n.checked_mul(d as usize)),
                ) && fused
                    .input_values()
                    .all(|v| graph.value(v).producer().is_none())
                    && graph.consumers(out).is_empty()
                    && !captured.contains(&out)
                {
                    return None;
                }
                Some((vec![compare.id(), select.id()], fused))
            })
            .collect();
        crate::drift::rewrite::install(graph, groups)?;
        Ok(())
    }
}

pub(in super::super) struct FuseRegions;

impl OptimizationPass for FuseRegions {
    fn name(&self) -> &str {
        "MLDriftFuseRegions"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        let Ok(order) = graph.topological_order() else {
            return Ok(());
        };
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let supported: HashMap<_, _> = order
            .iter()
            .filter_map(|&id| {
                let node = graph.node(id);
                // Lexical uses are not ordinary consumer edges. Preserve
                // their producer and value identity through the rewrite.
                if node.output_values().any(|value| captured.contains(&value)) {
                    return None;
                }
                instruction(graph, node).map(|op| (id, op))
            })
            .collect();
        // Contiguous topological intervals are convex. The rewrite cannot
        // create a dependency cycle through an external operation.
        let mut groups = Vec::new();
        let mut standalone_powers = HashMap::new();
        for (position, members) in order.split(|id| !supported.contains_key(id)).enumerate() {
            let Some(&last) = members.last() else {
                continue;
            };
            let mut absorbed = absorb_mean_powers(graph, members, &standalone_powers, &captured);
            if members.len() == 1
                && absorbed.is_empty()
                && !matches!(supported[&last].op, MATMUL | COMPARE_SELECT_CODE)
            {
                if graph.node(last).op_type == "Pow" {
                    standalone_powers.insert(last, position);
                }
                continue;
            }
            absorbed.extend_from_slice(members);
            if let Some((replacement, imports)) = make_node(graph, &supported, &absorbed, &captured)
            {
                let group = imports.into_iter().chain(absorbed).collect();
                groups.push((group, replacement));
            }
        }
        crate::drift::rewrite::install(graph, groups)?;
        Ok(())
    }
}

/// A private singleton Pow used by a region's reduction can cross an
/// unrelated topological separator. Every predecessor comes before Pow in
/// the original order and every successor remains within the region, so
/// adding Pow to the interval preserves convexity even across the separator.
pub(super) fn absorb_mean_powers(
    graph: &Graph,
    members: &[NodeId],
    standalone_powers: &HashMap<NodeId, usize>,
    captured: &HashSet<ValueId>,
) -> Vec<NodeId> {
    if standalone_powers.is_empty() {
        return Vec::new();
    }
    let internal: HashSet<_> = members.iter().copied().collect();
    members
        .iter()
        .map(|&id| graph.node(id))
        .filter(|node| node.op_type == "ReduceMean" && node.is_default_domain())
        .flat_map(Node::input_values)
        .filter_map(|operand| {
            let value = graph.value(operand);
            let producer = value.producer()?;
            let &position = standalone_powers.get(&producer)?;
            (!value.is_graph_output()
                && !captured.contains(&operand)
                && graph.node(producer).outputs() == [Some(operand)]
                && graph
                    .consumers(operand)
                    .iter()
                    .all(|id| internal.contains(id)))
            .then_some((position, producer))
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|(_, id)| id)
        .collect()
}

/// Absorb an internal CastView used by a region Add or MatMul even when the cast
/// comes before the region's contiguous source interval.
pub(super) fn cast_import(
    graph: &Graph,
    instructions: &HashMap<NodeId, Instruction>,
    internal: &HashSet<NodeId>,
    captured: &HashSet<ValueId>,
    operand: ValueId,
) -> Option<(NodeId, ValueId, [i32; 4])> {
    let value = graph.try_value(operand)?;
    let producer = value.producer()?;
    let cast = graph.node(producer);
    if !cfg!(target_endian = "little")
        || cast_view_shape(graph, cast).is_none()
        || cast.has_runtime_artifact()
        || cast.outputs() != [Some(operand)]
        || value.dtype() != DataType::Float32
        || value.is_graph_output()
        || captured.contains(&operand)
    {
        return None;
    }
    let users = graph.consumers(operand);
    if !users.iter().all(|id| internal.contains(id))
        || !users
            .iter()
            .any(|id| matches!(instructions[id].op, ADD_CODE | MATMUL))
    {
        return None;
    }
    let [Some(source)] = cast.inputs() else {
        return None;
    };
    let raw = graph.try_value(*source)?;
    if raw.dtype() != DataType::Int64
        || graph.is_constant_initializer(*source)
        || raw.producer().is_some_and(|id| internal.contains(&id))
    {
        return None;
    }
    let raw_shape = as_static_shape(raw.tensor_shape()?)?;
    let elements = super::super::cast_elements(std::slice::from_ref(&raw_shape))?;
    let view = expand_bhwc(&as_static_shape(value.tensor_shape()?)?)?;
    (view.iter().product::<i32>() == elements).then_some((producer, *source, view))
}

pub(super) fn make_node(
    graph: &Graph,
    instructions: &HashMap<NodeId, Instruction>,
    members: &[NodeId],
    captured: &HashSet<ValueId>,
) -> Option<(Node, Vec<NodeId>)> {
    let internal: HashSet<_> = members.iter().copied().collect();
    let mut boundary = Vec::new();
    let mut imports = Vec::new();
    let mut cast_slots = Vec::new();
    let mut slots = HashMap::new();
    for &id in members {
        for operand in graph
            .node(id)
            .input_values()
            .skip(instructions[&id].first_operand)
            .take(instructions[&id].arity())
        {
            if !graph
                .value(operand)
                .producer()
                .is_some_and(|producer| internal.contains(&producer))
            {
                let next = boundary.len();
                slots.entry(operand).or_insert_with(|| {
                    if let Some((cast, source, shape)) =
                        cast_import(graph, instructions, &internal, captured, operand)
                    {
                        boundary.push(Some(source));
                        imports.push(cast);
                        cast_slots.push(next as i64);
                        cast_slots.extend(shape.map(i64::from));
                    } else {
                        boundary.push(Some(operand));
                    }
                    next
                });
            }
        }
    }
    if boundary.is_empty() {
        return None;
    }
    let mut program = Vec::with_capacity(members.len() * RECORD_WORDS);
    for &id in members {
        let node = graph.node(id);
        let op = &instructions[&id];
        let mut operands = node
            .input_values()
            .skip(op.first_operand)
            .take(op.arity())
            .map(|value| slots[&value] as i64);
        program.extend([
            i64::from(if op.op == SWISH { 7 } else { op.op }),
            operands.next()?,
            operands.next().unwrap_or(0),
        ]);
        program.extend(op.output.into_iter().map(i64::from));
        let mut geometry = op.geometry.map(i64::from);
        if op.op == COMPARE_SELECT_CODE {
            geometry[0] = operands.next()?;
            geometry[1] = operands.next()?;
        }
        program.extend(geometry);
        if op.op == SWISH {
            let sigmoid = boundary.len() + program.len() / RECORD_WORDS - 1;
            let input = slots[&node.input_values().next()?];
            program.extend([
                i64::from(super::super::MUL_CODE),
                input as i64,
                sigmoid as i64,
            ]);
            program.extend(op.output.map(i64::from));
            program.extend([0; 8]);
        }
        if op.bias {
            let conv = boundary.len() + program.len() / RECORD_WORDS - 1;
            let bias = operands.next()?;
            let channels = boundary.len() + program.len() / RECORD_WORDS;
            program.extend([
                i64::from(RESHAPE),
                bias,
                0,
                1,
                i64::from(op.output[1]),
                1,
                1,
            ]);
            program.extend([0; 8]);
            program.extend([i64::from(ADD_CODE), conv as i64, channels as i64]);
            program.extend(op.output.map(i64::from));
            program.extend([0; 8]);
        }
        slots.insert(
            node.output_values().next()?,
            boundary.len() + program.len() / RECORD_WORDS - 1,
        );
    }
    let mut outputs = Vec::new();
    let mut output_slots = Vec::new();
    for &id in members {
        let value = graph.node(id).output_values().next()?;
        if graph.value(value).is_graph_output()
            || graph
                .consumers(value)
                .into_iter()
                .any(|consumer| !internal.contains(&consumer))
        {
            outputs.push(value);
            output_slots.push(i64::try_from(slots[&value]).ok()?);
        }
    }
    if outputs.is_empty() {
        return None;
    }
    let root = *members.last()?;
    let mut node = Node::new(root, OP, boundary, outputs);
    node.name.clone_from(&graph.node(root).name);
    node.set_domain(DOMAIN);
    node.version = Some(1);
    node.attributes
        .insert("instructions".into(), Attribute::Ints(program));
    node.attributes
        .insert("output_slots".into(), Attribute::Ints(output_slots));
    if !cast_slots.is_empty() {
        node.attributes
            .insert("cast_imports".into(), Attribute::Ints(cast_slots));
    }
    Some((node, imports))
}
