use super::*;

/// Lower a capture-unsafe `If` whose branches are pure, side-effect-free
/// constant selections into an on-device `Where`, so its loop-invariant scalar
/// predicate is evaluated on the device every step and the decode collapses from
/// two captured CUDA graphs into one — with **no** per-step host `cond` readback
/// / graph split.
///
/// ## The seam this removes
///
/// A decoder's rotary-embedding cache selector exports as
/// `Greater(seq_len, T) → If → (cos_cache, sin_cache)`, where each `If` branch is
/// just `Constant`s emitting a full cos/sin table (a short-context table sized to
/// `T`, and a long-context table sized to the model's max positions). Executing
/// the `If` reads the predicate to the **host** every decode step to pick a
/// branch, which splits the captured graph in two around the read. During steady
/// decode the predicate is loop-invariant, yet the host round-trip and the
/// mid-step graph boundary cost real wall-clock time.
///
/// ## The rewrite (topology + shape driven, never model identity)
///
/// The pass fires on any `If` whose two branches contain **only** `Constant`
/// nodes (so each output depends on nothing but its own constant — pure, no outer
/// captures, guaranteed loop-invariant) and whose per-output branch tensors are
/// selectable on-device. For output `i` it emits
/// `Where(cond, then_const_i, else_const_i)`, keeping both branch tables resident
/// as constants and evaluating the *device* predicate (`Greater`'s bool output)
/// every step. The `If` and its subgraphs are deleted; `cond` is rewired to the
/// `Where`s. `Where`'s capture-safe path (see `kernels::where_op`) then folds
/// into the single captured graph.
///
/// ## Correctness (why the selection stays exact, including at the boundary)
///
/// `Where` recomputes the selection from the live predicate every step, so a
/// genuine branch flip is never missed — unlike a host memo, there is no stale
/// branch. Two shape cases:
///
/// * **Equal-shaped branches** — `then` and `else` tensors have identical shape.
///   The `Where` is a byte-exact select for either predicate value,
///   unconditionally correct for any consumer.
/// * **Differing leading dimension** (the LongRoPE case: `else` short table
///   `[T, ..]`, `then` long table `[maxpos, ..]`, `maxpos > T`, trailing dims
///   equal). The predicate must be `Greater`/`GreaterOrEqual(_, T)` and the
///   short table's leading dim must equal `T`. The short (`else`) table is padded
///   with zeros up to the long leading dim so both operands share the long
///   shape. When the predicate is false the short branch is selected: its
///   original `[0, T)` rows are preserved byte-for-byte, and the appended rows at
///   indices `>= T` are ones the *original* short table never had — so no
///   execution that was in-bounds against the original model can ever read them.
///   When the predicate is true the long branch is selected unchanged. The
///   selection therefore matches the original `If` for every predicate value and
///   crosses the `T` boundary exactly.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaOnDeviceConstantSelect;

/// One rewritten `If` output: the surviving `If`-output value (reused as the
/// `Where` output) plus the materialized constant operands for `Where`.
pub(super) struct SelectOutput {
    pub(super) value: ValueId,
    pub(super) dtype: DataType,
    pub(super) out_dims: Vec<usize>,
    /// `then` (predicate-true) constant, already sized to `out_dims`.
    pub(super) x_bytes: Vec<u8>,
    /// `else` (predicate-false) constant, padded to `out_dims`.
    pub(super) y_bytes: Vec<u8>,
}

pub(super) struct SelectPlan {
    pub(super) if_node: NodeId,
    pub(super) then_key: (NodeId, nxrt_ir::GraphAttribute),
    pub(super) else_key: (NodeId, nxrt_ir::GraphAttribute),
    pub(super) cond: ValueId,
    pub(super) name: String,
    pub(super) outputs: Vec<SelectOutput>,
}

impl OptimizationPass for CudaOnDeviceConstantSelect {
    fn name(&self) -> &str {
        "CudaOnDeviceConstantSelect"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "If" && matches!(node.domain(), "" | "ai.onnx")).then_some(id)
            })
            .collect();

        let session = MatchSession::new(graph)?;
        let mut thresholds = std::collections::HashMap::new();
        for matched in session.find_matches(
            &THRESHOLD,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            thresholds.insert(
                capture_value(&matched, "out")?,
                capture_value(&matched, "threshold")?,
            );
        }
        let mut plans: Vec<SelectPlan> = Vec::new();
        for if_node in candidates {
            let Some(then_branch) = graph.subgraphs().get(&(if_node, "then_branch".into())) else {
                continue;
            };
            let Some(else_branch) = graph.subgraphs().get(&(if_node, "else_branch".into())) else {
                continue;
            };
            if !branch_is_pure_constants(then_branch)? || !branch_is_pure_constants(else_branch)? {
                continue;
            }
            if let Some(plan) = self.plan_select(graph, ctx, if_node, &thresholds) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the host `If` first: its output values survive because
            // downstream consumers still reference them, so they can be reused
            // as the `Where` outputs (SSA: one producer, now the `Where`).
            graph.remove_node(plan.if_node);
            graph.remove_subgraph(plan.then_key.0, &plan.then_key.1);
            graph.remove_subgraph(plan.else_key.0, &plan.else_key.1);
            for (index, out) in plan.outputs.into_iter().enumerate() {
                if graph.try_value(out.value).is_none() {
                    continue;
                }
                let shape = static_shape(out.out_dims.clone());
                let x = graph.create_value(out.dtype, shape.clone());
                graph.set_initializer(
                    x,
                    WeightRef::Inline(
                        TensorData::from_raw(out.dtype, out.out_dims.clone(), out.x_bytes).into(),
                    ),
                );
                let y = graph.create_value(out.dtype, shape.clone());
                graph.set_initializer(
                    y,
                    WeightRef::Inline(
                        TensorData::from_raw(out.dtype, out.out_dims.clone(), out.y_bytes).into(),
                    ),
                );

                let mut value = graph.value_mut(out.value);
                value.set_dtype(out.dtype);
                value.set_shape(shape);

                let mut node = nxrt_ir::Node::new(
                    NodeId(0),
                    "Where",
                    vec![Some(plan.cond), Some(x), Some(y)],
                    vec![out.value],
                );
                node.name = format!("{}/on_device_select_{index}", plan.name);
                graph.insert_node(node);
            }
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaOnDeviceConstantSelect {
    pub(super) fn plan_select(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        if_node: NodeId,
        thresholds: &std::collections::HashMap<ValueId, ValueId>,
    ) -> Option<SelectPlan> {
        let node = graph.try_node(if_node)?;
        let cond = node.inputs().first().copied().flatten()?;
        let then_key = (if_node, "then_branch".into());
        let else_key = (if_node, "else_branch".into());
        let then_branch = graph.subgraphs().get(&then_key)?;
        let else_branch = graph.subgraphs().get(&else_key)?;

        let output_count = node.outputs().len();
        if output_count == 0
            || then_branch.outputs().len() != output_count
            || else_branch.outputs().len() != output_count
        {
            return None;
        }

        // The predicate-false / -true index tie (only needed when a branch is
        // padded): `cond = Greater/GreaterOrEqual(_, T)` with a scalar-int `T`.
        let threshold = thresholds
            .get(&cond)
            .and_then(|&value| scalar_int(graph, ctx, value));

        let mut outputs = Vec::with_capacity(output_count);
        for (i, &out_slot) in node.outputs().iter().enumerate().take(output_count) {
            let then_tensor = branch_constant(then_branch, then_branch.outputs()[i])?;
            let else_tensor = branch_constant(else_branch, else_branch.outputs()[i])?;
            if then_tensor.dtype != else_tensor.dtype {
                return None;
            }
            let dtype = then_tensor.dtype;
            let elem = dtype.byte_size();
            if elem == 0 || dtype.is_sub_byte() {
                return None;
            }
            let then_dims = then_tensor.dims.clone();
            let else_dims = else_tensor.dims.clone();
            let then_bytes: &[u8] = &then_tensor.data;
            let else_bytes: &[u8] = &else_tensor.data;
            // Guard against malformed constants before trusting the byte lengths.
            if then_bytes.len() != dims_bytes(&then_dims, elem)?
                || else_bytes.len() != dims_bytes(&else_dims, elem)?
            {
                return None;
            }

            let plan = if then_dims == else_dims {
                // Equal-shaped select: byte-exact for either predicate value.
                SelectOutput {
                    value: out_slot?,
                    dtype,
                    out_dims: then_dims,
                    x_bytes: then_bytes.to_vec(),
                    y_bytes: else_bytes.to_vec(),
                }
            } else {
                // Differing leading dim: the predicate-true (`then`) branch must
                // be the larger table; the predicate-false (`else`) branch is
                // padded, and its original leading dim must equal the `Greater`
                // threshold so the appended rows are provably never indexed.
                let (then_lead, then_trail) = split_leading(&then_dims)?;
                let (else_lead, else_trail) = split_leading(&else_dims)?;
                if then_trail != else_trail || then_lead <= else_lead {
                    return None;
                }
                let threshold = threshold?;
                // This tie is a RoPE-cache-pattern topological proxy, not a
                // general proof for arbitrary Ifs: the consumer only indexes
                // rows below `threshold` while the predicate is false.
                if i64::try_from(else_lead).ok()? != threshold {
                    return None;
                }
                let row_bytes = else_trail.iter().product::<usize>().checked_mul(elem)?;
                let mut y_bytes = else_bytes.to_vec();
                let pad_rows = then_lead.checked_sub(else_lead)?;
                y_bytes.resize(else_bytes.len() + pad_rows.checked_mul(row_bytes)?, 0);
                SelectOutput {
                    value: out_slot?,
                    dtype,
                    out_dims: then_dims,
                    x_bytes: then_bytes.to_vec(),
                    y_bytes,
                }
            };
            outputs.push(plan);
        }

        Some(SelectPlan {
            if_node,
            then_key,
            else_key,
            cond,
            name: node.name.clone(),
            outputs,
        })
    }
}

/// Whether every node in `branch` is a producer-less `Constant` with no formal
/// inputs — a pure, side-effect-free constant selection with no outer captures.
pub(super) fn branch_is_pure_constants(branch: &Graph) -> OptimizerResult<bool> {
    if !branch.inputs().is_empty() {
        return Ok(false);
    }
    let session = MatchSession::new(branch)?;
    let matched = session.find_matches(
        &CONSTANT,
        MatchOptions {
            budget_scope: MatchBudgetScope::Root,
            ..Default::default()
        },
    )?;
    Ok(matched.len() == branch.num_nodes()
        && matched.iter().all(|m| {
            matches!(
                branch.node(m.nodes()[0]).attr("value"),
                Some(Attribute::Tensor(_))
            )
        }))
}

/// Read the `Constant` tensor backing branch output `out`, or `None` if `out` is
/// not produced by a default-domain `Constant` with a `value` tensor attribute.
pub(super) fn branch_constant(branch: &Graph, out: ValueId) -> Option<&TensorData> {
    let producer = branch.try_value(out)?.producer()?;
    let node = branch.try_node(producer)?;
    match node.attr("value") {
        Some(Attribute::Tensor(tensor)) => Some(tensor),
        _ => None,
    }
}

/// Read a single-element integer value, whether backed by an initializer or a
/// `Constant` node. Returns `None` for non-integer or multi-element tensors.
pub(super) fn scalar_int(graph: &Graph, ctx: &PassContext, value: ValueId) -> Option<i64> {
    let tensor_owned;
    let tensor: &TensorData = if let Some(weight) = graph.initializers().get(&value) {
        match weight {
            WeightRef::Inline(tensor) => tensor,
            WeightRef::Unresolved { .. } => return None,
            WeightRef::External { .. } => {
                tensor_owned = TensorData::from_raw(
                    weight.dtype(),
                    weight.dims().to_vec(),
                    ctx.initializer_bytes(weight)?.to_vec(),
                );
                &tensor_owned
            }
        }
    } else {
        let producer = graph.try_value(value)?.producer()?;
        match graph.try_node(producer)?.attr("value") {
            Some(Attribute::Tensor(tensor)) => tensor,
            _ => return None,
        }
    };
    if tensor.dims.iter().product::<usize>() != 1 {
        return None;
    }
    match tensor.dtype {
        DataType::Int64 => Some(i64::from_le_bytes(tensor.data.get(..8)?.try_into().ok()?)),
        DataType::Int32 => Some(i64::from(i32::from_le_bytes(
            tensor.data.get(..4)?.try_into().ok()?,
        ))),
        _ => None,
    }
}

/// Split a shape into `(leading, trailing)` where `trailing` is `dims[1..]`.
pub(super) fn split_leading(dims: &[usize]) -> Option<(usize, Vec<usize>)> {
    let (&lead, trail) = dims.split_first()?;
    Some((lead, trail.to_vec()))
}

/// Byte length of a dense tensor of `dims` with `elem`-byte elements.
pub(super) fn dims_bytes(dims: &[usize], elem: usize) -> Option<usize> {
    dims.iter().product::<usize>().checked_mul(elem)
}

/// Recursively collect outer-scope value names captured by `graph` or any
/// descendant subgraph (both `Graph::subgraphs` and inline `Attribute::Graph` /
/// `Attribute::Graphs` attributes).
pub(super) fn required_outer_names_recursive(graph: &Graph) -> std::collections::HashSet<String> {
    let formal: std::collections::HashSet<ValueId> = graph.inputs().iter().copied().collect();
    let local_names: std::collections::HashSet<&str> = graph
        .values()
        .iter()
        .filter_map(|(_, v)| v.name.as_deref())
        .collect();
    let mut required = std::collections::HashSet::new();
    for (id, value) in graph.values().iter() {
        if value.producer().is_none()
            && !formal.contains(&id)
            && !graph.initializers().contains_key(&id)
            && let Some(name) = value.name.as_deref()
        {
            required.insert(name.to_owned());
        }
    }
    let mut visit_child = |child: &Graph| {
        for name in required_outer_names_recursive(child) {
            if !local_names.contains(name.as_str()) {
                required.insert(name);
            }
        }
    };
    for child in graph.subgraphs().values() {
        visit_child(child);
    }
    for node in graph.nodes().values() {
        for attr in node.attributes.values() {
            match attr {
                Attribute::Graph(body) => visit_child(body),
                Attribute::Graphs(bodies) => {
                    for body in bodies {
                        visit_child(body);
                    }
                }
                _ => {}
            }
        }
    }
    required
}

/// Collect every outer-scope [`ValueId`] lexically captured by any descendant
/// subgraph of `graph`.
pub(super) fn collect_captured_values(graph: &Graph) -> std::collections::HashSet<ValueId> {
    let mut captured: std::collections::HashSet<ValueId> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let names: std::collections::HashMap<&str, ValueId> = graph
        .values()
        .iter()
        .filter_map(|(id, v)| v.name.as_deref().map(|name| (name, id)))
        .collect();
    let mut record_child = |body: &Graph| {
        for name in required_outer_names_recursive(body) {
            if let Some(&vid) = names.get(name.as_str()) {
                captured.insert(vid);
            }
        }
    };
    for body in graph.subgraphs().values() {
        record_child(body);
    }
    for node in graph.nodes().values() {
        for attr in node.attributes.values() {
            match attr {
                Attribute::Graph(body) => record_child(body),
                Attribute::Graphs(bodies) => {
                    for body in bodies {
                        record_child(body);
                    }
                }
                _ => {}
            }
        }
    }
    captured
}

pub(super) const FUSED_GEMM_FUSION_ENABLE_ENV: &str = "NXRT_CUDA_ENABLE_FUSED_GEMM_FUSION";
