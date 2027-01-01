//! Once-resolved native state facts lowered from the canonical workflow.
use super::*;
use nxrt_ir::{Graph, NodeId, ValueId};
use nxrt_metadata::{
    LiteralValue, ShapeRecurrence, StateAliasing, StateKind, StateUpdate, TensorDimension,
};

/// A permission to attempt an exclusive append. Each invocation must still
/// prove the producer, positions, storage and ownership allow it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FixedKvAccess {
    Separate,
    MayAlias,
}

pub(crate) fn fixed_kv_access(
    group: &nxrt_metadata::DecoderStateGroup,
    port: &nxrt_metadata::DecoderStatePort,
    update: &StateUpdate,
) -> Option<FixedKvAccess> {
    use nxrt_metadata::StatePortRole;
    if group.kind != StateKind::FullAttention
        || !matches!(port.role, Some(StatePortRole::Key | StatePortRole::Value))
        || !matches!(update, StateUpdate::Replace)
    {
        return None;
    }
    Some(
        if group.layout == "head_major_bnsh" && group.aliasing == StateAliasing::Permitted {
            FixedKvAccess::MayAlias
        } else {
            FixedKvAccess::Separate
        },
    )
}

pub(super) struct NativeStateBindings {
    ports: HashMap<String, NativeStateBinding>,
    pub(super) has_host_append: bool,
}
pub(super) struct NativeStateBinding {
    // Resolve the inverse port map once. The append journal can retain an
    // input key without allocating a String per head or borrowing the session.
    pub(super) input: Arc<str>,
    pub(super) output: String,
    pub(super) output_slot: usize,
    pub update: StateUpdate,
    pub sequence_axis: Option<usize>,
    pub exact_cpu_update: Option<ExactCpuUpdate>,
    pub(super) indexed_attention: bool,
    pub(super) single_slot_alias: bool,
    pub(super) multi_slot_alias: Option<MultiSlotAlias>,
    pub(super) verify_state: VerifyState,
    batch_axis: Option<usize>,
    shape: Vec<Dim>,
    dtype: DataType,
    bounded: Option<(usize, usize)>,
    seed_shape: Vec<usize>,
    seed: SeedBytes,
}
#[derive(Clone, Copy)]
pub(super) enum ExactCpuUpdate {
    Append { token_axis: usize },
    Replace,
}

#[derive(Clone, Copy)]
pub(super) enum VerifyState {
    CompactKv(u32, VerifyOutputPolicy),
    WholeReplacement,
    Unsupported,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VerifyOutputPolicy {
    KernelSized,
    CallerSizedRetained,
    #[cfg(feature = "staged-kv-tail-test-probe")]
    CallerSizedProbe,
}
enum SeedBytes {
    Scalar(Vec<u8>),
    Elements(Tensor),
}

fn private_incoming_use(graph: &Graph, input: ValueId) -> Option<(NodeId, u32)> {
    let uses = graph.value(input).consumers().uses();
    let &[(consumer, slot)] = uses.as_slice() else {
        return None;
    };
    // Positional uses omit both graph returns and reads through lexical capture.
    if graph.outputs().contains(&input) || has_capture(graph, input) {
        return None;
    }
    Some((consumer, slot))
}

// Admit only an actual compiled partition whose state output is a Scatter
// of its own input. The only source of indices is the decoder's position port.
fn fixed_slot_partition(
    session: &InferenceSession,
    past: &str,
    present: &str,
    positions: &str,
) -> Option<()> {
    let producer = fixed_kv_partition(session, past, present, positions, true, false)?;
    nxrt_session::plugin_interop::plugin_supports_host_alias(
        producer, past, present, positions, 2, 1,
    )
    .then_some(())
}

/// A static writer can be queried once at load. A variable-width writer
/// still needs the actual invocation extent. Its node ID is local to the
/// selected graph and is never used to index an outer mixed graph.
#[derive(Clone, Copy)]
pub(crate) enum MultiSlotAlias {
    FixedRows(u32),
    Dynamic(NodeId),
}

impl MultiSlotAlias {
    pub(crate) fn permits(
        self,
        session: &InferenceSession,
        past: &str,
        present: &str,
        positions: &str,
        rows: u32,
    ) -> bool {
        match self {
            Self::FixedRows(n) => n == rows,
            Self::Dynamic(id) => nxrt_session::plugin_interop::plugin_supports_host_alias(
                session
                    .whole_native_graph()
                    .expect("validated whole-program writer")
                    .node(id),
                past,
                present,
                positions,
                2,
                rows,
            ),
        }
    }
}

pub(crate) fn fixed_multi_slot_partition(
    session: &InferenceSession,
    past: &str,
    present: &str,
    positions: &str,
) -> Option<MultiSlotAlias> {
    let graph = session.graph();
    let producer = session.host_alias_writer(past, present, positions)?;
    let body = nxrt_session::plugin_interop::plugin_shape_graph(producer)?;
    let port = |ids: &[ValueId], name: &str| {
        ids.iter()
            .copied()
            .find(|&id| body.value(id).name.as_deref() == Some(name))
    };
    let input = port(body.inputs(), past)?;
    let output = port(body.outputs(), present)?;
    let slot = port(body.inputs(), positions)?;
    let scatter = body.node(body.value(output).producer()?);
    let supports = |rows| {
        nxrt_session::plugin_interop::plugin_supports_host_alias(
            producer, past, present, positions, 2, rows,
        )
    };
    match scatter.op_type.as_str() {
        "TensorScatter" => {
            let out = graph
                .outputs()
                .iter()
                .copied()
                .find(|&id| graph.value(id).name.as_deref() == Some(present))?;
            if !graph.value(out).consumers().is_empty() || has_capture(graph, out) {
                return None;
            }
            // Check the immutable Gather index against the executable source.
            fixed_kv_body(body, graph, input, output, positions, false, false)?;
        }
        "ScatterElements" => {
            fixed_kv_body(body, body, input, output, positions, true, false)?;
            check_position_axes(graph, body, scatter)?;
        }
        _ => return None,
    }
    match body.value(slot).tensor_shape()?.as_slice() {
        [Dim::Static(1), Dim::Static(rows)] => {
            let rows = u32::try_from(*rows).ok()?;
            let update = scatter
                .inputs()
                .get(if scatter.op_type == "TensorScatter" {
                    1
                } else {
                    2
                })
                .copied()
                .flatten()?;
            complete_tail_shape(body, input, update, slot)?;
            (rows != 0 && supports(rows)).then_some(MultiSlotAlias::FixedRows(rows))
        }
        _ if session
            .whole_native_graph()?
            .try_node(producer.id())
            .is_some_and(|node| std::ptr::eq(node, producer))
            && (scatter.op_type == "TensorScatter" || supports(1)) =>
        {
            Some(MultiSlotAlias::Dynamic(producer.id()))
        }
        _ => None,
    }
}

fn check_position_axes(graph: &Graph, body: &Graph, scatter: &nxrt_ir::Node) -> Option<()> {
    use nxrt_ir::Attribute;
    let [Some(_), Some(indices), Some(_)] = scatter.inputs() else {
        return None;
    };
    let expand = body.node(body.value(*indices).producer()?);
    let unsqueezed = expand.inputs().first().copied().flatten()?;
    let unsqueeze = body.node(body.value(unsqueezed).producer()?);
    let mut axes: Vec<i64> = if let Some(Attribute::Ints(values)) = unsqueeze.attr("axes") {
        values.clone()
    } else if let Some(Some(axes_id)) = unsqueeze.inputs().get(1) {
        let decode_i64 = |td: &nxrt_ir::TensorData| -> Option<Vec<i64>> {
            (td.dtype == DataType::Int64 && td.data.len().is_multiple_of(8)).then(|| {
                td.data
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            })
        };
        if let Some(nxrt_ir::WeightRef::Inline(td)) = body.initializers().get(axes_id)
            && body.is_constant_initializer(*axes_id)
        {
            decode_i64(td)?
        } else if let Some(pid) = body.value(*axes_id).producer()
            && body.node(pid).op_type == "Constant"
            && let Some(Attribute::Tensor(td)) = body.node(pid).attr("value")
        {
            decode_i64(td)?
        } else if let Some(name) = body.value(*axes_id).name.as_deref()
            && let Some(outer_id) = graph
                .initializers()
                .keys()
                .copied()
                .find(|&id| graph.value(id).name.as_deref() == Some(name))
            && graph.is_constant_initializer(outer_id)
            && let Some(nxrt_ir::WeightRef::Inline(td)) = graph.initializers().get(&outer_id)
        {
            decode_i64(td)?
        } else {
            return None;
        }
    } else {
        return None;
    };
    if axes.len() != 2 {
        return None;
    }
    for axis in &mut axes {
        if *axis < 0 {
            *axis += 4;
        }
    }
    axes.sort_unstable();
    if axes != [1, 3] {
        return None;
    }
    Some(())
}

fn fixed_kv_partition<'a>(
    session: &'a InferenceSession,
    past: &str,
    present: &str,
    positions: &str,
    single_slot: bool,
    shared_tail_shape: bool,
) -> Option<&'a nxrt_ir::Node> {
    let graph = session.graph();
    let past_id = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(past))?;
    let present_id = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(present))?;
    let producer = graph.value(present_id).producer()?;
    if private_incoming_use(graph, past_id)?.0 != producer
        || (!single_slot
            && (!graph.value(present_id).consumers().is_empty() || has_capture(graph, present_id)))
    {
        return None;
    }
    // Only caller-sized tails can project across multiple regions. Always
    // resolve the actual writer, even when one region covers every node.
    if !shared_tail_shape && !single_slot {
        session.whole_native_graph()?;
    }
    let writer = session.host_alias_writer(past, present, positions)?;
    let body = nxrt_session::plugin_interop::plugin_shape_graph(writer)?;
    let input = body
        .inputs()
        .iter()
        .copied()
        .find(|&id| body.value(id).name.as_deref() == Some(past))?;
    let output = body
        .outputs()
        .iter()
        .copied()
        .find(|&id| body.value(id).name.as_deref() == Some(present))?;
    // The shape replay graph declares partition-boundary initializers as
    // formal inputs. For compact verification, consult the executable graph
    // to distinguish those constants from real overridable graph inputs.
    let constant_graph = if single_slot { body } else { graph };
    fixed_kv_body(
        body,
        constant_graph,
        input,
        output,
        positions,
        single_slot,
        shared_tail_shape,
    )?;
    Some(writer)
}

fn has_capture(graph: &Graph, value: ValueId) -> bool {
    graph
        .captured_inputs_by_node()
        .values()
        .any(|captures| captures.contains(&value))
}

#[cfg(test)]
fn fixed_slot_body(body: &Graph, input: ValueId, output: ValueId, positions: &str) -> Option<()> {
    fixed_kv_body(body, body, input, output, positions, true, false)
}

fn fixed_kv_body(
    body: &Graph,
    constant_graph: &Graph,
    input: ValueId,
    output: ValueId,
    positions: &str,
    single_slot: bool,
    shared_tail_shape: bool,
) -> Option<()> {
    use nxrt_ir::Attribute;

    let producer_of = |id| body.value(id).producer().map(|id| body.node(id));
    let scatter = producer_of(output)?;
    if !scatter.is_default_domain()
        || !scatter.overload.is_empty()
        || scatter.inputs().first().copied().flatten() != Some(input)
    {
        return None;
    }
    // All other consumers must read the outgoing state. Aliasing could
    // otherwise expose overwritten rows to a reader of the previous version.
    if private_incoming_use(body, input)? != (scatter.id(), 0) {
        return None;
    }
    let slot = match scatter.op_type.as_str() {
        "TensorScatter" => {
            // FixedKvAppend only lends rank-four BNSH backing. TensorScatter
            // defaults to the penultimate axis; either spelling selects S.
            if !matches!(scatter.attr("axis"), None | Some(Attribute::Int(2 | -2)))
                || !body
                    .effective_opset(scatter)
                    .is_some_and(|version| version >= 24)
                || scatter.attr("mode").is_some_and(
                    |mode| !matches!(mode, Attribute::String(mode) if mode == b"linear"),
                )
            {
                return None;
            }
            let [Some(_), Some(update), Some(indices)] = scatter.inputs() else {
                return None;
            };
            if !single_slot {
                let gather = producer_of(*indices)?;
                let positions = gather.inputs().first().copied().flatten()?;
                complete_tail_shape(body, input, *update, positions)?;
            }
            // Validate the writer's extent independently of the position shape:
            // TensorScatter starts at one scalar but can write many rows.
            if single_slot
                && !matches!(
                    body.value(*update).tensor_shape()?.as_slice(),
                    [_, _, Dim::Static(1), _]
                )
            {
                return None;
            }
            let gather = producer_of(*indices)?;
            let [Some(slot), Some(index)] = gather.inputs() else {
                return None;
            };
            let Some(nxrt_ir::WeightRef::Inline(index_value)) =
                constant_graph.initializers().get(index)
            else {
                return None;
            };
            if !gather.is_default_domain()
                || gather.op_type != "Gather"
                || !gather.overload.is_empty()
                || body.value(*slot).tensor_shape()?.len() != 2
                || !matches!(gather.attr("axis"), Some(Attribute::Int(1 | -1)))
                || !constant_graph.is_constant_initializer(*index)
                || !index_value.dims.is_empty()
                || index_value.dtype != DataType::Int64
                || index_value.data.as_slice() != [0; 8]
            {
                return None;
            }
            *slot
        }
        "ScatterElements"
            if matches!(scatter.attr("axis"), Some(Attribute::Int(2 | -2)))
                && scatter.attr("reduction").is_none() =>
        {
            let expand = producer_of(scatter.inputs().get(1).copied().flatten()?)?;
            let unsqueeze = producer_of(expand.inputs().first().copied().flatten()?)?;
            if !expand.is_default_domain()
                || expand.op_type != "Expand"
                || !expand.overload.is_empty()
                || !unsqueeze.is_default_domain()
                || unsqueeze.op_type != "Unsqueeze"
                || !unsqueeze.overload.is_empty()
            {
                return None;
            }
            let slot = unsqueeze.inputs().first().copied().flatten()?;
            if !single_slot {
                let [Some(_), Some(_), Some(updates)] = scatter.inputs() else {
                    return None;
                };
                complete_tail_shape(body, input, *updates, slot)?;
                let [Some(_), Some(axes)] = unsqueeze.inputs() else {
                    return None;
                };
                let nxrt_ir::WeightRef::Inline(axes_values) =
                    constant_graph.initializers().get(axes)?
                else {
                    return None;
                };
                if !constant_graph.is_constant_initializer(*axes)
                    || axes_values.dtype != DataType::Int64
                    || axes_values.dims != [2]
                    || axes_values.data.len() != 16
                {
                    return None;
                }
                let mut axes = [0; 2];
                for (axis, bytes) in axes.iter_mut().zip(axes_values.data.chunks_exact(8)) {
                    *axis = i64::from_le_bytes(bytes.try_into().ok()?);
                    if *axis < 0 {
                        *axis += 4;
                    }
                }
                axes.sort_unstable();
                if axes != [1, 3] {
                    return None;
                }
                let [Some(_), Some(target)] = expand.inputs() else {
                    return None;
                };
                let shape = producer_of(*target)?;
                if !shape.is_default_domain()
                    || !shape.overload.is_empty()
                    || shape.op_type != "Shape"
                    || !shape.attributes.is_empty()
                {
                    return None;
                }
                let [Some(shape_source)] = shape.inputs() else {
                    return None;
                };
                if shape_source != updates
                    && (!shared_tail_shape
                        || body.value(*shape_source).tensor_shape()?
                            != body.value(*updates).tensor_shape()?)
                {
                    return None;
                }
            }
            slot
        }

        _ => return None,
    };
    (body.inputs().contains(&slot) && body.value(slot).name.as_deref() == Some(positions))
        .then_some(())
}

// BNSH candidate rows must use the decoder's position extent and cover
// exactly the same batch, heads and channels as the retained history.
fn complete_tail_shape(
    body: &Graph,
    history: ValueId,
    updates: ValueId,
    positions: ValueId,
) -> Option<()> {
    let history = body.value(history).tensor_shape()?;
    let updates = body.value(updates).tensor_shape()?;
    let positions = body.value(positions).tensor_shape()?;
    let (
        [Dim::Static(1), Dim::Static(heads), _, Dim::Static(width)],
        [
            Dim::Static(1),
            Dim::Static(update_heads),
            draft,
            Dim::Static(update_width),
        ],
        [Dim::Static(1), positions_rows],
    ) = (history.as_slice(), updates.as_slice(), positions.as_slice())
    else {
        return None;
    };
    (*heads != 0
        && *width != 0
        && heads == update_heads
        && width == update_width
        && draft == positions_rows)
        .then_some(())
}

pub(crate) struct FixedStageSeed(SeedBytes);

impl FixedStageSeed {
    pub(crate) fn initialize(&self, tensor: &mut Tensor) -> anyhow::Result<()> {
        self.0.write(tensor.unique_host_bytes_mut()?)
    }

    pub(crate) fn initialize_zeroed(&self, tensor: &mut Tensor) -> anyhow::Result<()> {
        if matches!(&self.0, SeedBytes::Scalar(bytes) if bytes.iter().all(|&b| b == 0)) {
            return Ok(());
        }
        self.initialize(tensor)
    }
}

/// Resolve standalone stream seeds in stage order using the same contracts
/// as whole-graph decode. Only exact static shapes can reuse fixed buffers.
pub(crate) fn fixed_stage_seeds(
    session: &InferenceSession,
    io: &DecoderAbi,
    ports: &[(String, String)],
) -> anyhow::Result<Vec<FixedStageSeed>> {
    let pairs = ports.iter().map(|(i, o)| (o.clone(), i.clone())).collect();
    let mut bindings = NativeStateBindings::resolve(session, Some(io), &pairs)?.ports;
    ports.iter().map(|(input, _)| {
        let binding = bindings.remove(input)
            .with_context(|| format!("missing fixed state '{input}'. Use whole-graph execution"))?;
        anyhow::ensure!(
            binding.shape.iter().map(|d| d.as_static()).eq(binding.seed_shape.iter().copied().map(Some)),
            "pipeline state '{input}' needs a static shape matching its initializer. Use whole-graph execution"
        );
        Ok(FixedStageSeed(binding.seed))
    }).collect()
}

impl NativeStateBindings {
    pub fn resolve(
        session: &InferenceSession,
        io: Option<&DecoderAbi>,
        pairs: &HashMap<String, String>,
    ) -> anyhow::Result<Self> {
        let mut bindings = HashMap::new();
        let explicit_replace = io
            .and_then(|io| io.state_pairs.as_ref())
            .into_iter()
            .flatten()
            .map(|p| p.input.as_str())
            .collect::<HashSet<_>>();
        for (output, input) in pairs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| &meta.name == input)
                .with_context(|| format!("declared state input '{input}' is absent"))?;
            let mut declared_ports =
                io.into_iter()
                    .flat_map(|io| &io.state_groups)
                    .flat_map(|group| {
                        group
                            .ports
                            .iter()
                            .filter(move |port| &port.input == input)
                            .map(move |port| (group, port))
                    });
            let declared = declared_ports.next();
            anyhow::ensure!(
                declared_ports.next().is_none(),
                "state '{input}' is assigned to multiple state groups; declare one actual owner/update contract"
            );
            if let Some((_, port)) = declared {
                anyhow::ensure!(
                    &port.output == output,
                    "state '{input}' past/present pairing conflicts with its canonical group; bind its actual output '{}' instead of '{output}'",
                    port.output
                );
            }
            if declared.is_some_and(|(group, _)| group.kind == StateKind::CompressedAttention) {
                continue;
            }
            // TensorScatter updates a slice inside the graph. The host receives
            // a complete fixed tensor and must snapshot it as a replacement.
            // A logical sequence axis here does not imply a growing output.
            let indexed = declared.is_some_and(|(group, _)| {
                matches!(group.update, Some(StateUpdate::IndexedScatter { .. }))
            });
            let update = if indexed {
                anyhow::ensure!(
                    io.and_then(|abi| abi.static_cache.as_ref())
                        .is_some_and(|spec| spec.key_cache_inputs.contains(input)
                            || spec.value_cache_inputs.contains(input)),
                    "indexed state '{input}' lacks an explicit fixed cache contract"
                );
                StateUpdate::Replace
            } else {
                declared
                    .and_then(|(g, _)| g.update.clone())
                    .unwrap_or_else(|| {
                        if explicit_replace.contains(input.as_str()) {
                            StateUpdate::Replace
                        } else {
                            StateUpdate::Append
                        }
                    })
            };
            if matches!(update, StateUpdate::Replace) {
                anyhow::ensure!(
                    indexed || declared.is_none_or(|(group, _)| group.sequence_axis.is_none()),
                    "state '{input}' whole replacement must not claim a prefix-reuse sequence axis"
                );
                anyhow::ensure!(
                    !declared.is_some_and(|(_, port)| matches!(
                        port.recurrence,
                        ShapeRecurrence::Growing { .. }
                    )),
                    "state '{input}' whole replacement needs invariant or bounded recurrence, not growing append semantics"
                );
            }
            let sequence_axis = if matches!(update, StateUpdate::Replace) {
                None
            } else {
                declared
                    .and_then(|(g, _)| g.sequence_axis)
                    .or_else(|| meta.shape.len().checked_sub(2))
            };
            let batch_axis = declared
                .map(|(_, p)| p.batch_axis)
                .unwrap_or_else(|| (!meta.shape.is_empty()).then_some(0));
            let mut effective_shape = meta.shape.clone();
            if let Some((_, port)) = declared {
                let kind = crate::pipeline::workflow_value_dtype(input, &port.contract.dtype)?;
                anyhow::ensure!(
                    kind == meta.dtype && port.contract.shape.len() == meta.shape.len(),
                    "state '{input}' canonical contract dtype/rank differs from its actual graph input"
                );
                for (axis, (contract, actual)) in
                    port.contract.shape.iter().zip(&meta.shape).enumerate()
                {
                    if let TensorDimension::Fixed(expected) = contract {
                        let expected=usize::try_from(*expected).with_context(||format!("state '{input}' contract axis {axis} is negative or exceeds Host address space"))?;
                        if let Dim::Static(actual) = actual {
                            anyhow::ensure!(
                                expected == *actual,
                                "state '{input}' canonical extent {expected} at axis {axis} differs from actual graph extent {actual}"
                            );
                        }
                        effective_shape[axis] = Dim::Static(expected);
                    }
                }
            }
            let bounded = match declared.map(|(_,p)|&p.recurrence) {
                Some(ShapeRecurrence::Bounded{axis,..}) => Some((*axis,declared.and_then(|(_,p)|p.maximum_extent).with_context(||format!("state '{input}' bounded maximum is not a resolved integer literal; declare the real prepared context bound before Native admission"))?)),
                _=>None,
            };
            let initial = declared.and_then(|(_, p)| p.initializer.as_ref());
            anyhow::ensure!(
                declared.is_none() || initial.is_some(),
                "state '{input}' has no resolved workflow initializer; declare an actual typed literal seed or a unique declared empty-state producer rather than silently zeroing runtime/application data"
            );
            if let Some(initial) = initial
                && let nxrt_metadata::DecoderStateInitializerOrigin::ComputedEmpty {
                    component,
                    output_port,
                    value_binding,
                } = &initial.origin
            {
                anyhow::ensure!(
                    declared.is_some_and(|(group, _)| group.kind == StateKind::FullAttention)
                        && matches!(update, StateUpdate::Append),
                    "state '{input}' computed empty producer '{component}.{output_port}' ({value_binding}) requires FullAttention Append ownership"
                );
                let axis = sequence_axis
                    .context("computed empty append seed has no declared sequence axis")?;
                anyhow::ensure!(
                    initial.contract.shape.get(axis) == Some(&TensorDimension::Fixed(0))
                        && matches!(&initial.value,LiteralValue::Elements(values) if values.is_empty()),
                    "state '{input}' computed empty producer '{component}.{output_port}' must declare exactly zero sequence extent and zero elements; do not replace a nonempty or opaque initializer"
                );
                for (index, dimension) in initial.contract.shape.iter().enumerate() {
                    if index == axis || Some(index) == batch_axis {
                        continue;
                    }
                    anyhow::ensure!(
                        matches!((dimension,effective_shape.get(index)),(TensorDimension::Fixed(expected),Some(Dim::Static(actual))) if *expected>0 && usize::try_from(*expected).ok()==Some(*actual)),
                        "state '{input}' computed empty producer '{component}.{output_port}' axis {index} {dimension:?} does not match the actual admitted decoder extent {:?}; retain its real typed geometry",
                        effective_shape.get(index)
                    );
                }
            }
            let mut seed_shape = Vec::new();
            if let Some(initial) = initial {
                let declared_dtype =
                    crate::pipeline::workflow_value_dtype(input, &initial.contract.dtype)?;
                anyhow::ensure!(
                    declared_dtype == meta.dtype,
                    "state '{input}' initializer dtype differs from the actual graph port"
                );
                anyhow::ensure!(
                    initial.contract.shape.len() == meta.shape.len(),
                    "state '{input}' initializer rank differs from the actual graph input"
                );
                for (axis, dim) in initial.contract.shape.iter().enumerate() {
                    let extent=match dim {
                        TensorDimension::Fixed(n)=>usize::try_from(*n).with_context(||format!("state '{input}' initializer axis {axis} is negative or exceeds Host address space"))?,
                        _ if Some(axis)==batch_axis=>1,
                        _ if Some(axis)==sequence_axis && matches!(update,StateUpdate::Append)=>0,
                        _ if matches!(effective_shape[axis], Dim::Static(_))=>effective_shape[axis].as_static().unwrap(),
                        _=>bail!("state '{input}' initializer axis {axis} is unresolved; declare its actual initial extent (zero for an empty bounded table)"),
                    };
                    seed_shape.push(extent);
                }
            } else {
                // Direct graph ABI pairs have zero initialization semantics.
                // A shape-specialized graph can expect a nonempty prefix, but
                // the logical seed remains empty until that prefix is restored.
                for (axis, dim) in meta.shape.iter().enumerate() {
                    seed_shape.push(match dim {
                    _ if Some(axis)==batch_axis=>1,
                    _ if Some(axis)==sequence_axis && matches!(update, StateUpdate::Append)=>0,
                    Dim::Static(n)=>*n,
                    _=>bail!("state '{input}' has an unresolved non-batch/non-append dimension {axis}; supply an explicit workflow initializer"),
                });
                }
            }
            let seed = match initial.map(|i| &i.value) {
                Some(LiteralValue::Scalar(value)) => {
                    let (bytes, dtype) = crate::pipeline::literal_element_bytes(
                        value,
                        &initial.unwrap().contract.dtype,
                    )
                    .with_context(|| {
                        format!("resolve literal initializer for Native state '{input}'")
                    })?;
                    anyhow::ensure!(
                        dtype == meta.dtype,
                        "state '{input}' initializer dtype differs from the actual graph port"
                    );
                    SeedBytes::Scalar(bytes)
                }
                Some(LiteralValue::Elements(values)) => {
                    let expected = seed_shape
                        .iter()
                        .try_fold(1usize, |a, b| a.checked_mul(*b))
                        .context("state initializer element count overflow")?;
                    anyhow::ensure!(
                        values.len() == expected,
                        "state '{input}' initializer elements do not fill the actual initial shape"
                    );
                    let element_bytes = meta
                        .dtype
                        .checked_storage_bytes(1)
                        .context("state initializer dtype has no element storage width")?;
                    let prototype = tensor::host_tensors_for_session(session)?.fill(
                        meta.dtype,
                        seed_shape.clone(),
                        |output| {
                            for (slot, value) in output.chunks_exact_mut(element_bytes).zip(values)
                            {
                                let (part, _) = crate::pipeline::literal_element_bytes(
                                    value,
                                    &initial.unwrap().contract.dtype,
                                )
                                .map_err(Box::<dyn std::error::Error + Send + Sync>::from)?;
                                slot.copy_from_slice(&part);
                            }
                            Ok(())
                        },
                    )?;
                    SeedBytes::Elements(prototype)
                }
                None => SeedBytes::Scalar(vec![
                    0;
                    meta.dtype.checked_storage_bytes(1).context(
                        "state zero seed dtype has no numeric storage width"
                    )?
                ]),
            };
            if let Some((axis, _)) = bounded {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' bounded recurrence axis is outside its actual rank"
                );
            }
            if let Some(axis) = batch_axis {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' request batch axis is outside its actual rank"
                );
            }
            if let Some(axis) = sequence_axis {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' append sequence axis is outside its actual rank"
                );
            }
            let aliasing = declared
                .map(|(group, _)| group.aliasing)
                .or_else(|| io.and_then(|abi| abi.aliasing))
                .unwrap_or_default();
            let exact_cpu_update = if aliasing == StateAliasing::Required {
                None
            } else {
                match (&update, sequence_axis) {
                    (StateUpdate::Append, Some(token_axis))
                        if declared.is_none_or(|(group, _)| {
                            matches!(
                                group.kind,
                                StateKind::FullAttention
                                    | StateKind::MultiLatentAttention
                                    | StateKind::SlidingAttention
                            )
                        }) =>
                    {
                        Some(ExactCpuUpdate::Append { token_axis })
                    }
                    (StateUpdate::Replace, None)
                        if declared.is_none_or(|(group, _)| group.kind == StateKind::Recurrent) =>
                    {
                        Some(ExactCpuUpdate::Replace)
                    }
                    _ => None,
                }
            };
            let fixed_kv = declared.and_then(|(group, port)| fixed_kv_access(group, port, &update));
            let positions = io.and_then(|io| io.position_ids_input.as_deref());
            // A declared write-start vector is not the per-token position proof
            // used by the fixed-slot alias and verification optimizations.
            let aliasable = !indexed && fixed_kv == Some(FixedKvAccess::MayAlias);
            let multi_slot_alias = if aliasable {
                positions.and_then(|positions| {
                    fixed_multi_slot_partition(session, input, output, positions)
                })
            } else {
                None
            };
            let single_slot_alias = aliasable
                && positions.is_some_and(|positions| match multi_slot_alias {
                    Some(proof) => proof.permits(session, input, output, positions, 1),
                    None => fixed_slot_partition(session, input, output, positions).is_some(),
                });
            let verify_contract = positions
                .filter(|_| {
                    !indexed && fixed_kv.is_some()
                        && matches!(meta.dtype, DataType::Float16 | DataType::Float8E4M3FN |DataType::BFloat16|DataType::Float32)
                        && declared.is_some_and(|(group, _)| {
                            nxrt_metadata::named_state_kv_layout(&group.layout)
                                == Some(nxrt_metadata::KvCacheLayout::head_major_bnsh())
                        })
                })
                .and_then(|positions| {
                    if let Some(rows) =
                        fixed_kv_partition(session, input, output, positions, false, false)
                            .and_then(|node| {
                                nxrt_session::plugin_interop::plugin_host_kv_tail_rows(
                                    node, input, output, positions,
                                )
                            })
                    {
                        return Some((rows, VerifyOutputPolicy::KernelSized));
                    }
                    let node =
                        fixed_kv_partition(session, input, output, positions, false, true)?;
                    if let Some(rows) = nxrt_session::plugin_interop::plugin_host_retained_kv_tail_rows(
                        node, input, output, positions,
                    ) {
                        return Some((rows, VerifyOutputPolicy::CallerSizedRetained));
                    }
                    #[cfg(feature = "staged-kv-tail-test-probe")]
                    {
                        nxrt_session::plugin_interop::plugin_staged_caller_sized_kv_tail_rows_for_test(
                            node, input, output, positions,
                        )
                        .map(|rows| (rows, VerifyOutputPolicy::CallerSizedProbe))
                    }
                    #[cfg(not(feature = "staged-kv-tail-test-probe"))]
                    None
                });
            let verify_state = match verify_contract {
                Some((rows, policy)) => VerifyState::CompactKv(rows, policy),
                None if matches!(update, StateUpdate::Replace)
                    && declared.is_some_and(|(group, _)| {
                        matches!(group.kind, StateKind::Recurrent | StateKind::Encoder)
                    }) =>
                {
                    VerifyState::WholeReplacement
                }
                None => VerifyState::Unsupported,
            };
            let (output_slot, out) = session
                .outputs()
                .iter()
                .enumerate()
                .find(|(_, meta)| &meta.name == output)
                .with_context(|| format!("state '{input}' present output '{output}' is absent"))?;
            anyhow::ensure!(
                out.dtype == meta.dtype && out.shape.len() == meta.shape.len(),
                "state '{input}' past/present dtype or rank differs"
            );
            let binding = NativeStateBinding {
                input: Arc::from(input.as_str()),
                output: output.clone(),
                output_slot,
                update,
                sequence_axis,
                exact_cpu_update,
                indexed_attention: fixed_kv.is_some()
                    && declared.is_some_and(|(group, _)| {
                        nxrt_metadata::named_state_kv_layout(&group.layout)
                            == Some(nxrt_metadata::KvCacheLayout::head_major_bnsh())
                    }),
                single_slot_alias,
                multi_slot_alias,
                verify_state,
                batch_axis,
                shape: effective_shape,
                dtype: meta.dtype,
                bounded,
                seed_shape,
                seed,
            };
            binding.validate_shape(input, meta.dtype, &binding.seed_shape, 0)?;
            if let SeedBytes::Elements(bytes) = &binding.seed {
                let n = binding
                    .seed_shape
                    .iter()
                    .try_fold(1usize, |a, b| a.checked_mul(*b))
                    .context("state initializer element count overflow")?;
                anyhow::ensure!(
                    meta.dtype.checked_storage_bytes(n) == Some(bytes.as_bytes().len()),
                    "state '{input}' initializer elements do not fill the declared initial shape"
                );
            }
            bindings.insert(input.clone(), binding);
        }
        let has_host_append = bindings
            .values()
            .any(|b| b.single_slot_alias || b.multi_slot_alias.is_some());
        Ok(Self {
            ports: bindings,
            has_host_append,
        })
    }
    /// A graph with an appended terminal consumer must independently
    /// prove every alias permitted by the original invocation at this width.
    pub(super) fn admits_sibling(
        &self,
        session: &InferenceSession,
        positions: Option<&str>,
        rows: usize,
    ) -> bool {
        let Ok(n) = u32::try_from(rows) else {
            return false;
        };
        self.ports.values().all(|state| {
            if (rows == 1 && !state.single_slot_alias)
                || (rows > 1 && state.multi_slot_alias.is_none())
            {
                return true;
            }
            positions.is_some_and(|position| {
                match fixed_multi_slot_partition(session, &state.input, &state.output, position) {
                    Some(proof) => proof.permits(session, &state.input, &state.output, position, n),
                    None => {
                        rows == 1
                            && fixed_slot_partition(session, &state.input, &state.output, position)
                                .is_some()
                    }
                }
            })
        })
    }
    pub fn get(&self, name: &str) -> Option<&NativeStateBinding> {
        self.ports.get(name)
    }
    pub(super) fn only_fixed_attention(&self, capacity: usize) -> bool {
        !self.ports.is_empty()
            && self.ports.values().all(|binding| {
                binding.indexed_attention
                    && binding.is_zero_seed()
                    && matches!(binding.seed_shape.as_slice(), [1, _, rows, _] if *rows == capacity)
            })
    }

    pub fn replacements(&self) -> impl Iterator<Item = &String> {
        self.ports
            .iter()
            .filter(|(_, b)| matches!(b.update, StateUpdate::Replace))
            .map(|(name, _)| name)
    }

    /// Whether any declared replacement state has bounded variable-length
    /// recurrence (such as coordinate history), which must retain whole-state
    /// host snapshots rather than KV-only in-place CPU cache bindings.
    pub fn has_bounded_replacement(&self) -> bool {
        self.ports
            .values()
            .any(|b| matches!(b.update, StateUpdate::Replace) && b.bounded.is_some())
    }
}
impl NativeStateBinding {
    pub fn shared_output_shape(
        &self,
        logical_len: usize,
        allocator: &nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator,
    ) -> Option<(DataType, Vec<usize>)> {
        if !allocator.supports_dtype(self.dtype)
            || (self.dtype != DataType::Float32 && !matches!(self.update, StateUpdate::Replace))
        {
            return None;
        }
        match self.update {
            StateUpdate::Replace if self.bounded.is_none() => nxrt_ir::as_static_shape(&self.shape),
            StateUpdate::Append => {
                let sequence_axis = self.sequence_axis?;
                if self
                    .bounded
                    .is_some_and(|(axis, max)| axis != sequence_axis || logical_len > max)
                {
                    return None;
                }
                self.shape
                    .iter()
                    .enumerate()
                    .map(|(axis, dim)| {
                        if axis == sequence_axis {
                            Some(logical_len)
                        } else {
                            dim.as_static()
                        }
                    })
                    .collect()
            }
            _ => None,
        }
        .map(|shape| (self.dtype, shape))
    }

    pub fn validate_shape(
        &self,
        name: &str,
        dtype: DataType,
        shape: &[usize],
        logical_len: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            dtype == self.dtype && shape.len() == self.shape.len(),
            "Native state '{name}' dtype/rank differs from its resolved graph contract"
        );
        for (axis, (actual, declared)) in shape.iter().zip(&self.shape).enumerate() {
            if let Some((bound_axis, max)) = self.bounded
                && axis == bound_axis
            {
                if let Dim::Static(expected) = declared {
                    anyhow::ensure!(
                        actual == expected,
                        "Native bounded state '{name}' axis {axis} contradicts its fixed graph extent {expected}"
                    );
                }
                anyhow::ensure!(
                    *actual <= max,
                    "Native state '{name}' axis {axis} extent {actual} exceeds declared bounded maximum {max}"
                );
                continue;
            }
            if Some(axis) == self.sequence_axis && matches!(self.update, StateUpdate::Append) {
                anyhow::ensure!(
                    *actual == logical_len,
                    "Native append state '{name}' axis {axis} extent {actual} differs from actual logical length {logical_len}"
                );
                continue;
            }
            if let Dim::Static(expected) = declared {
                anyhow::ensure!(
                    actual == expected,
                    "Native state '{name}' axis {axis} extent {actual} differs from declared {expected}"
                );
            }
        }
        Ok(())
    }
    pub(super) fn input_rank(&self) -> usize {
        self.shape.len()
    }

    pub(super) fn seed_shape(&self) -> &[usize] {
        &self.seed_shape
    }

    pub(super) fn dtype(&self) -> DataType {
        self.dtype
    }

    /// The dirty-row cursor only describes fixed, zero-seeded attention
    /// states. Never scan a full element initializer on each token.
    pub(super) fn has_zero_tail(&self, tensor: &Tensor) -> bool {
        self.single_slot_alias
            && tensor.dtype == self.dtype
            && tensor.shape == self.seed_shape
            && matches!(&self.seed, SeedBytes::Scalar(pattern) if pattern.iter().all(|&byte| byte == 0))
    }

    /// A move gives the source the destination's empty state. Nonzero
    /// initializers are valid when both sides define the same reset image.
    pub(super) fn same_reset_image(&self, other: &Self) -> bool {
        self.dtype == other.dtype
            && self.seed_shape == other.seed_shape
            && match (&self.seed, &other.seed) {
                (SeedBytes::Scalar(a), SeedBytes::Scalar(b)) => a == b,
                (SeedBytes::Elements(a), SeedBytes::Elements(b)) => a.as_bytes() == b.as_bytes(),
                _ => false,
            }
    }

    /// Only a fixed zero image with exclusive ownership and both append
    /// widths can be restored by retaining a cursor instead of the payload.
    pub(super) fn can_checkpoint_rows(&self, owner: &Arc<past_state::NativePastTensor>) -> bool {
        self.single_slot_alias
            && self.multi_slot_alias.is_some()
            && owner.dtype == self.dtype
            && owner.dtype.byte_size() != 0
            && owner.shape == self.seed_shape
            && matches!(owner.shape.as_slice(), &[1, _, _, _])
            && owner.layout.is_contiguous(&owner.shape)
            && Arc::strong_count(owner) == 1
            && Arc::weak_count(owner) == 0
            && owner.require_host_cache_completion().is_ok()
            && self.is_zero_seed()
    }

    pub(super) fn is_zero_seed(&self) -> bool {
        match &self.seed {
            SeedBytes::Scalar(pattern) => pattern.iter().all(|&byte| byte == 0),
            SeedBytes::Elements(tensor) => tensor.as_bytes().iter().all(|&byte| byte == 0),
        }
    }

    pub(super) fn write_seed(&self, output: &mut [u8]) -> anyhow::Result<()> {
        self.seed.write(output)
    }
}

impl SeedBytes {
    pub(crate) fn write(&self, output: &mut [u8]) -> anyhow::Result<()> {
        match self {
            SeedBytes::Scalar(pattern) => {
                if let Some(&byte) = pattern.first()
                    && pattern.iter().all(|&b| b == byte)
                {
                    output.fill(byte);
                } else {
                    for chunk in output.chunks_exact_mut(pattern.len()) {
                        chunk.copy_from_slice(pattern);
                    }
                }
            }
            SeedBytes::Elements(bytes) => {
                let bytes = bytes.as_bytes();
                anyhow::ensure!(
                    output.len() == bytes.len(),
                    "explicit state initializer elements cannot be broadcast to a different batch; declare a scalar seed or the exact admitted batch"
                );
                output.copy_from_slice(bytes);
            }
        }
        Ok(())
    }
}

impl NativeStateBinding {
    pub fn seed(&self, session: &InferenceSession, batch: usize) -> anyhow::Result<Tensor> {
        let mut shape = self.seed_shape.clone();
        if let Some(axis) = self.batch_axis {
            shape[axis] = batch;
        }
        let allocator = tensor::host_tensors_for_session(session)?;
        Ok(allocator.fill(self.dtype, shape, |output| {
            self.write_seed(output)
                .map_err(Box::<dyn std::error::Error + Send + Sync>::from)
        })?)
    }
}
impl NativeStateBindings {
    pub fn requires_host_seed(&self) -> bool {
        self.ports
            .values()
            .filter(|binding| matches!(binding.update, StateUpdate::Replace))
            .any(|binding| {
                binding.bounded.is_some()
                    || binding.shape.len() < 3
                    || match &binding.seed {
                        SeedBytes::Scalar(bytes) => bytes.iter().any(|byte| *byte != 0),
                        SeedBytes::Elements(tensor) => {
                            tensor.as_bytes().iter().any(|byte| *byte != 0)
                        }
                    }
            })
    }
    pub fn payload_bytes(&self, append: bool, max_context: usize) -> anyhow::Result<u64> {
        self.ports
            .iter()
            .filter(|(_, binding)| matches!(binding.update, StateUpdate::Append) == append)
            .try_fold(0u64, |sum, (name, binding)| {
                let mut shape = binding.seed_shape.clone();
                if let Some(axis) = binding.batch_axis {
                    shape[axis] = 1;
                }
                if append {
                    let axis = binding
                        .sequence_axis
                        .with_context(|| format!("append state '{name}' has no sequence axis"))?;
                    shape[axis] = max_context;
                    if let Some((bound_axis, max)) = binding.bounded {
                        shape[bound_axis] = if bound_axis == axis {
                            max_context.min(max)
                        } else {
                            max
                        };
                    }
                } else if let Some((axis, max)) = binding.bounded {
                    shape[axis] = max;
                }
                let count = shape
                    .iter()
                    .try_fold(1usize, |a, b| a.checked_mul(*b))
                    .with_context(|| format!("state '{name}' major numeric extent overflow"))?;
                let bytes = binding
                    .dtype
                    .checked_storage_bytes(count)
                    .with_context(|| format!("state '{name}' numeric payload overflow"))?;
                sum.checked_add(u64::try_from(bytes)?)
                    .context("Native state numeric payload totals exceed u64")
            })
    }
}
impl NativeStateBinding {
    pub fn validate_transition(
        &self,
        name: &str,
        before: &[usize],
        after: &[usize],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            before.len() == after.len(),
            "Native state '{name}' changed rank across its declared update"
        );
        for (axis, (old, new)) in before.iter().zip(after).enumerate() {
            let varying = if matches!(self.update, StateUpdate::Append) {
                self.sequence_axis
            } else {
                self.bounded.map(|(axis, _)| axis)
            };
            if varying == Some(axis) {
                continue;
            }
            anyhow::ensure!(
                old == new,
                "Native state '{name}' changed invariant axis {axis} from {old} to {new}; declare the actual bounded recurrence instead of guessing from shape"
            );
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl NativeStateBinding {
    pub(super) fn wants_retained_host_cache(
        &self,
        verification: nxrt_metadata::TargetVerification,
    ) -> bool {
        self.single_slot_alias
            || (verification == nxrt_metadata::TargetVerification::PrefixEquivalent
                && self.has_retained_kv_tail())
    }

    pub(super) fn has_retained_kv_tail(&self) -> bool {
        matches!(
            self.verify_state,
            VerifyState::CompactKv(_, VerifyOutputPolicy::CallerSizedRetained)
        )
    }
}

impl NativeDecodeSession {
    #[cfg(target_os = "macos")]
    pub(crate) fn configure_retained_host_kv_allocator(
        &mut self,
        resources: impl FnOnce() -> anyhow::Result<nxrt_ep_cpu::CpuMemoryResources>,
    ) -> anyhow::Result<()> {
        // Plugin sessions with a shared device tensor allocator already allocate
        // page-aligned zero-copy shared buffers; copying them into a CPU
        // allocator would break shared-buffer identity.
        if self.shared_state_allocator.is_some() {
            return Ok(());
        }
        if self
            .state_bindings
            .ports
            .values()
            .any(|state| state.wants_retained_host_cache(self.target_verification))
        {
            let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources()?)?;
            let allocator = nxrt_session::HostTensorAllocator::new(Arc::new(cpu))?;
            anyhow::ensure!(
                self.current_len == 0,
                "retained Host KV allocation must be configured before decoding; reset the Native decoder first"
            );
            // A single-row first forward can alias a seed and never return an
            // independent present tensor for the ordinary retention path.
            if self.past.iter().any(|(name, _)| {
                self.state_bindings
                    .get(name)
                    .is_some_and(|binding| binding.single_slot_alias)
            }) {
                let mut staged = PendingPastMap::new(
                    self.semantic_payload_scope.as_ref(),
                    self.past.iter().map(|(name, state)| {
                        let replace = self
                            .state_bindings
                            .get(name)
                            .is_some_and(|binding| binding.single_slot_alias);
                        Ok((name.as_str(), state.shape.len(), replace))
                    }),
                )?;
                let alignment = cpu::retained_cache_alignment()?;
                for (name, state) in self.past.iter() {
                    if self
                        .state_bindings
                        .get(name)
                        .is_some_and(|binding| binding.single_slot_alias)
                        && let Some(retained) =
                            allocator.try_copy_retained_host_cache(state, alignment)?
                    {
                        staged.insert_owned(name, retained, state.shape.len())?;
                    } else {
                        staged.insert_shared(name, Arc::clone(state));
                    }
                }
                self.past = staged.finish()?;
            }
            self.retained_host_kv_allocator = Some(allocator);
        }
        Ok(())
    }

    pub(super) fn initial_replacement_map(&self) -> anyhow::Result<NativePastMap> {
        let names = self.state_bindings.replacements().collect::<Vec<_>>();
        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            names.iter().map(|name| {
                Ok((
                    name.as_str(),
                    self.state_bindings.get(name).unwrap().shape.len(),
                    true,
                ))
            }),
        )?;
        for name in names {
            let binding = self.state_bindings.get(name).unwrap();
            let tensor = if self.has_plugin_fused
                && let (Some(allocator), Some(scope)) =
                    (&self.shared_state_allocator, &self.semantic_payload_scope)
                && let Some((dtype, shape)) = binding.shared_output_shape(0, allocator)
                && shape == binding.seed_shape
                && let Some(bytes) =
                    nxrt_ir::checked_expected_bytes(dtype, &shape).filter(|&bytes| bytes > 0)
            {
                use nxrt_ep_api::ExternalDeviceAllocation;
                let host = self.session.host_tensor_allocator()?;
                let buffer = shared_state_pool::Buffer::acquire(
                    None,
                    0,
                    name.as_str(),
                    shared_state_pool::SlotLifetime::PersistentState,
                    bytes,
                    || {
                        let funding = scope.reserve_external(
                            u64::try_from(bytes)?,
                            crate::ProcessorAllocationRole::SemanticState,
                        )?;
                        Ok((allocator.allocate(dtype, &shape)?, funding))
                    },
                )?;
                // Touch/zero every page of the MetalSharedTensor once at load
                // time so Apple Paravirtual Metal maps the backing pages before
                // GPU command submission instead of hitting a ~200x per-submit
                // paravirtual page-fault cliff on unfaulted shared buffers.
                // SAFETY: `buffer` is exclusively owned and `bytes` wide.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(buffer.address().as_ptr().cast::<u8>(), bytes)
                };
                binding.write_seed(dst)?;
                // SAFETY: the entire `bytes` backing was initialized above.
                unsafe { host.adopt_plugin_output(dtype, shape, buffer, ()) }?
            } else {
                let tensor = binding.seed(&self.session, 1).with_context(|| {
                    format!("stage actual initial tensor for Native state '{name}'")
                })?;
                #[cfg(target_os = "macos")]
                let tensor = if let Some(allocator) = &self.retained_host_kv_allocator
                    && binding.single_slot_alias
                {
                    allocator
                        .prepare_retained_host_cache(tensor, cpu::retained_cache_alignment()?)?
                } else {
                    tensor
                };
                tensor
            };
            let rank = tensor.shape.len();
            next.insert_owned(name, tensor, rank)?;
        }
        next.finish()
    }

    pub(super) fn try_reset_fixed_past_in_place(&mut self) -> anyhow::Result<bool> {
        // Keep the original backing across requests only when the entire map
        // can be reset together. A shared snapshot forces independent seeds.
        let plugin_storage = self.uses_shared_outputs();
        let mut retained = false;
        let replacement_count = self.state_bindings.replacements().count();
        if replacement_count == 0 || self.past.len() != replacement_count {
            return Ok(false);
        }
        let Some(entries) = self.past.exclusive_entries() else {
            return Ok(false);
        };
        // Validate every entry before mutating anything so rollback is automatic.
        for name in self.state_bindings.replacements() {
            let binding = self.state_bindings.get(name).unwrap();
            let Some(owner) = entries.get_mut(name) else {
                return Ok(false);
            };
            let Some(tensor) =
                Arc::get_mut(owner).and_then(past_state::NativePastTensor::ready_mut)
            else {
                return Ok(false);
            };
            if binding.single_slot_alias && !plugin_storage {
                if tensor.retained_host_owner().is_none() {
                    return Ok(false);
                }
                retained = true;
            }
            if tensor.dtype != binding.dtype()
                || tensor.shape != binding.seed_shape()
                || !tensor.layout.is_contiguous(&tensor.shape)
            {
                return Ok(false);
            }
            let Ok(bytes) = tensor.unique_host_bytes_mut() else {
                return Ok(false);
            };
            if let SeedBytes::Elements(seed) = &binding.seed
                && seed.try_as_host_bytes()?.len() != bytes.len()
            {
                return Ok(false);
            }
        }
        if !plugin_storage && !retained {
            return Ok(false);
        }
        let dirty_rows = self.kv_dirty_rows;
        for (name, owner) in entries.iter_mut() {
            let binding = self.state_bindings.get(name).unwrap();
            let tensor = Arc::get_mut(owner)
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("validated exclusive state tensor");
            if binding.single_slot_alias
                && binding.is_zero_seed()
                && let Some(clear) = cpu::prepare_fixed_kv_clear(tensor, 0, dirty_rows)
            {
                clear();
                continue;
            }
            binding.write_seed(
                tensor
                    .unique_host_bytes_mut()
                    .expect("validated writable state tensor"),
            )?;
        }
        Ok(true)
    }
}

#[cfg(test)]
pub(super) mod fixed_slot_tests {
    use super::*;
    use nxrt_ir::{Attribute, GraphAttribute, Node, static_shape};

    #[test]
    fn fixed_prefix_move_rejects_mismatched_reset_images_before_exchange() -> anyhow::Result<()> {
        let (mut source, mut target) = crate::native_decode::tests::fixed_test_pair(4)?;
        source.decode(&[3], 0)?;
        target.state_bindings.ports.get_mut("history").unwrap().seed =
            SeedBytes::Scalar(1f32.to_le_bytes().to_vec());
        let error = source.transfer_fixed_prefix_to(&mut target).unwrap_err();
        assert!(error.to_string().contains("initializer"), "{error:#}");
        assert_eq!((source.current_len(), target.current_len()), (1, 0));
        assert_eq!(source.decode(&[5], 1)?[0][0], 8.);
        Ok(())
    }

    fn scatter_graph() -> (Graph, ValueId, ValueId) {
        scatter_rows(1)
    }

    fn scatter_rows(rows: usize) -> (Graph, ValueId, ValueId) {
        let mut body = Graph::new();
        body.set_opset_import(String::new(), 29);
        let past = body.create_named_value("past", DataType::Float32, static_shape([1, 1, 4, 1]));
        let present =
            body.create_named_value("present", DataType::Float32, static_shape([1, 1, 4, 1]));
        let positions =
            body.create_named_value("positions", DataType::Int64, static_shape([1, rows]));
        let axes = body.create_named_value("axes", DataType::Int64, static_shape([2]));
        let shape = body.create_named_value("target", DataType::Int64, static_shape([4]));
        let view = body.create_value(DataType::Int64, static_shape([1, 1, rows, 1]));
        let indices = body.create_value(DataType::Int64, static_shape([1, 1, rows, 1]));
        let updates =
            body.create_named_value("updates", DataType::Float32, static_shape([1, 1, rows, 1]));
        for (id, values) in [
            (axes, &[1i64, 3][..]),
            (shape, &[1i64, 1, rows as i64, 1][..]),
        ] {
            let data = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            body.set_initializer(
                id,
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![values.len()],
                    data,
                ))),
            );
        }
        body.add_input(updates);
        body.add_input(past);
        body.add_input(positions);
        body.add_output(present);
        body.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(positions), Some(axes)],
            vec![view],
        ));
        body.insert_node(Node::new(
            NodeId(1),
            "Expand",
            vec![Some(view), Some(shape)],
            vec![indices],
        ));
        let mut scatter = Node::new(
            NodeId(2),
            "ScatterElements",
            vec![Some(past), Some(indices), Some(updates)],
            vec![present],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        body.insert_node(scatter);
        (body, past, present)
    }

    #[test]
    #[ignore = "requires the production MLX plugin and Metal"]
    fn fixed_mlx_scatter_uses_the_actual_region_and_exact_row_count() -> anyhow::Result<()> {
        use nxrt_session::plugin_interop::{NativePluginSpec, PluginPlacement};
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").context("set NXRT_MLX_PLUGIN_PATH")?;
        for (mixed, registered) in [
            (false, false),
            (true, false),
            #[cfg(target_os = "macos")]
            (false, true),
            #[cfg(target_os = "macos")]
            (true, true),
        ] {
            for rows in [1, 2] {
                let (mut graph, past, _) = scatter_rows(rows);
                let dims = [1, 1, rows, 1];
                if mixed {
                    let updates = graph.inputs()[0];
                    let positions = graph.inputs()[2];
                    let raw =
                        graph.create_named_value("raw", DataType::Float8E4M3FN, static_shape(dims));
                    graph.set_inputs(vec![raw, past, positions]);
                    let mut cast = Node::new(NodeId(3), "Cast", vec![Some(raw)], vec![updates]);
                    cast.attributes.insert(
                        "to".into(),
                        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
                    );
                    graph.insert_node(cast);
                }
                let placement = if mixed {
                    PluginPlacement::AllowCpuFallback
                } else {
                    PluginPlacement::Exclusive
                };
                let plugin = nxrt_session::PluginExecutionProvider::new(
                    NativePluginSpec::host(
                        path.clone().into(),
                        None,
                        "mlx",
                        "mlx",
                        Default::default(),
                        placement,
                    )?,
                    Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
                )?;
                let mut session = InferenceSession::builder()
                    .model_graph(graph, Arc::new(nxrt_loader::WeightStore::default()))
                    .execution_provider(Arc::new(plugin))
                    .build()?;
                let plan = session.heterogeneous_plan().expect("compiled Host plan");
                assert_eq!(plan.partitions.len(), if mixed { 2 } else { 1 });
                assert_eq!(session.whole_native_graph().is_some(), !mixed);
                let proof = fixed_multi_slot_partition(&session, "past", "present", "positions")
                    .with_context(|| {
                        format!("expected exact compiled scatter for mixed={mixed}, registered={registered}, rows={rows}")
                    })?;
                let permits = |n| proof.permits(&session, "past", "present", "positions", n);
                assert!(permits(rows as u32));
                assert!(!permits(3 - rows as u32));
                let mut state = Tensor::from_f32(&[1, 1, 4, 1], &[9.; 4])?;
                #[cfg(target_os = "macos")]
                if registered {
                    let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                        retained_fixture_resources()?,
                    )?;
                    state = nxrt_session::HostTensorAllocator::new(Arc::new(cpu))?
                        .prepare_retained_host_cache(state, cpu::retained_cache_alignment()?)?;
                    assert!(state.retained_host_owner().is_some());
                }
                let address = state.as_bytes().as_ptr();
                let (name, update) = if mixed {
                    (
                        "raw",
                        Tensor::from_raw(DataType::Float8E4M3FN, dims.to_vec(), &vec![0x38; rows])?,
                    )
                } else {
                    ("updates", Tensor::from_f32(&dims, &vec![1.; rows])?)
                };
                let mut expected = [9.; 4];
                for start in [4, 0, 4 - rows, 0] {
                    let ids = (start..start + rows).map(|n| n as i64).collect::<Vec<_>>();
                    let positions = Tensor::from_i64(&[1, rows], &ids)?;
                    let loan = nxrt_session::ExternalTensorBinding::alias_host(
                        "past", "present", &mut state,
                    );
                    // SAFETY: the exact compiled writer completed synchronously on
                    // its exclusive Host state. Positions are consecutive.
                    let result = unsafe {
                        session.run_with_external_tensor_bindings(
                            nxrt_session::RegionInputs::Tensors(&[
                                (name, &update),
                                ("positions", &positions),
                            ]),
                            &mut [loan],
                        )
                    };
                    if start == 4 {
                        assert!(result.is_err());
                    } else {
                        assert!(result?.0[0].is_none());
                        expected[start..start + rows].fill(1.);
                    }
                    assert_eq!(state.as_bytes().as_ptr(), address);
                    assert_eq!(state.to_vec_f32(), expected);
                    if start == 4 - rows {
                        let clear = cpu::prepare_fixed_kv_clear(&mut state, 0, rows)
                            .context("reclaim completed rows before resubmission")?;
                        clear();
                        expected[..rows].fill(0.);
                        assert_eq!(state.to_vec_f32(), expected);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fixed_slot_scatter_requires_exclusive_use_of_the_incoming_version() {
        let (mut body, past, present) = scatter_graph();
        assert!(fixed_slot_body(&body, past, present, "positions").is_some());

        let scatter = body.value(present).producer().unwrap();
        body.node_mut(scatter).set_overload("alternate");
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
        body.node_mut(scatter).overload_mut().clear();

        let old_reader = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
        body.insert_node(Node::new(
            NodeId(3),
            "Identity",
            vec![Some(past)],
            vec![old_reader],
        ));
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
    }

    #[test]
    fn fixed_slot_scatter_rejects_lexical_reads_of_the_incoming_version() {
        let (mut body, past, present) = scatter_graph();
        let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
        let observed = body.create_value(DataType::Float32, static_shape([1, 1, 4, 1]));
        body.add_input(condition);
        body.add_output(observed);
        let reader = body.insert_node(Node::new(
            NodeId(3),
            "If",
            vec![Some(condition)],
            vec![observed],
        ));
        let branch = |captured| {
            let mut graph = Graph::new();
            let captured =
                graph.create_named_value(captured, DataType::Float32, static_shape([1, 1, 4, 1]));
            let out = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 1]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(captured)],
                vec![out],
            ));
            graph.add_output(out);
            graph
        };
        for name in ["then_branch", "else_branch"] {
            body.set_subgraph(reader, GraphAttribute::single(name), branch("present"));
        }
        assert!(fixed_slot_body(&body, past, present, "positions").is_some());

        body.set_subgraph(
            reader,
            GraphAttribute::single("then_branch"),
            branch("past"),
        );
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
    }

    #[test]
    fn fixed_slot_incoming_version_cannot_be_returned_by_its_graph() {
        let (mut graph, past, _) = scatter_graph();
        assert!(private_incoming_use(&graph, past).is_some());
        graph.add_output(past);
        assert!(private_incoming_use(&graph, past).is_none());
    }

    #[cfg(unix)]
    fn fixture_plugin(
        compact: bool,
        retained: bool,
    ) -> anyhow::Result<(
        tempfile::TempDir,
        Arc<nxrt_session::PluginExecutionProvider>,
    )> {
        fixture_with_placement(
            compact,
            retained,
            nxrt_session::plugin_interop::PluginPlacement::Exclusive,
        )
    }

    #[cfg(unix)]
    fn fixture_with_placement(
        compact: bool,
        retained: bool,
        placement: nxrt_session::plugin_interop::PluginPlacement,
    ) -> anyhow::Result<(
        tempfile::TempDir,
        Arc<nxrt_session::PluginExecutionProvider>,
    )> {
        let directory = tempfile::tempdir()?;
        let library = directory
            .path()
            .join(format!("fixture{}", std::env::consts::DLL_SUFFIX));
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let headers = manifest.join("../nxrt-ort-sys/third_party/onnxruntime/include");
        let source = manifest.join("src/native_decode/fixtures/host_alias_failure.c");
        let mut cc = std::process::Command::new("cc");
        if compact {
            cc.arg("-DNXRT_VERIFY_TAIL_FIXTURE")
                .arg("-I")
                .arg(manifest.join("../nxrt-ep-api/include"));
        }
        if retained {
            cc.arg("-DNXRT_RETAINED_VERIFY_TAIL_FIXTURE");
        }
        let output = cc
            .arg(if cfg!(target_os = "macos") {
                "-dynamiclib"
            } else {
                "-shared"
            })
            .arg("-fPIC")
            .arg("-I")
            .arg(headers)
            .arg("-o")
            .arg(&library)
            .arg(source)
            .output()
            .context("build Native Host alias failure fixture with the system C compiler")?;
        anyhow::ensure!(
            output.status.success(),
            "compile Host alias failure fixture: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
        let plugin = Arc::new(nxrt_session::PluginExecutionProvider::new(
            nxrt_session::plugin_interop::NativePluginSpec::host(
                library,
                None,
                "HostAliasFailureFixture",
                "cpu",
                Default::default(),
                placement,
            )?,
            cpu,
        )?);
        Ok((directory, plugin))
    }

    #[cfg(unix)]
    #[test]
    fn undeclared_compiled_scatter_failure_does_not_expose_the_committed_cache()
    -> anyhow::Result<()> {
        let (_directory, plugin) = fixture_plugin(false, false)?;
        let (graph, _, _) = scatter_graph();
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::default()))
            .execution_provider(plugin)
            .build()?;
        let partition = session
            .host_alias_writer("past", "present", "positions")
            .and_then(nxrt_session::plugin_interop::plugin_shape_graph)
            .context("fixture ScatterElements must be compiled into the mock partition")?;
        assert!(
            fixed_slot_body(
                partition,
                partition
                    .inputs()
                    .iter()
                    .copied()
                    .find(|id| partition.value(*id).name.as_deref() == Some("past"))
                    .unwrap(),
                partition.outputs()[0],
                "positions"
            )
            .is_some()
        );
        assert!(fixed_slot_partition(&session, "past", "present", "positions").is_none());

        let history = [1f32, 2., 3., 4.];
        let past = Tensor::from_f32(&[1, 1, 4, 1], &history)?;
        let positions = Tensor::from_i64(&[1, 1], &[2])?;
        let updates = Tensor::from_f32(&[1, 1, 1, 1], &[17.])?;
        let inputs = [
            ("past", &past),
            ("positions", &positions),
            ("updates", &updates),
        ];
        let error = session.run(&inputs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fixture wrote historical output then failed"),
            "{error}"
        );
        assert_eq!(past.to_vec_f32(), history);
        assert_eq!(session.run(&inputs)?[0].to_vec_f32(), [1., 2., 17., 4.]);
        assert_eq!(past.to_vec_f32(), history);
        Ok(())
    }

    #[cfg(unix)]
    #[derive(Clone, Copy, PartialEq)]
    enum VerifyGraph {
        KernelSized,
        Retained,
        RetainedWithCpuConsumer,
    }

    #[cfg(unix)]
    fn verify_fixture_graph(
        hybrid: bool,
        heads: usize,
        kind: VerifyGraph,
    ) -> anyhow::Result<Graph> {
        let mixed = kind == VerifyGraph::RetainedWithCpuConsumer;
        let caller_sized = kind != VerifyGraph::KernelSized;
        use nxrt_mobius::builder::{GraphBuilder, Input, Limits};

        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 24,
            max_inline_bytes: 1024,
        });
        let time = if mixed {
            2.into()
        } else {
            graph.symbol("draft")?
        };
        let ids = graph.input("ids", DataType::Int64, vec![1.into(), time])?;
        let positions = graph.input("positions", DataType::Int64, vec![1.into(), time])?;
        let past = graph.input(
            "past",
            DataType::Float16,
            vec![1.into(), 2.into(), 8.into(), 1.into()],
        )?;
        let counter = hybrid
            .then(|| graph.input("counter", DataType::Int64, vec![1.into()]))
            .transpose()?;
        let mut ops = graph.ops();
        let f16 = ops.cast(&ids, DataType::Float16)?;
        let one_head = ops.onnx("Unsqueeze", &[(&f16).into(), Input::Ints(&[1, 3])], &[])?;
        let updates = if heads == 1 {
            one_head
        } else {
            ops.onnx(
                "Concat",
                &[(&one_head).into(), (&one_head).into()],
                &[("axis", Attribute::Int(1))],
            )?
        };
        let present = if hybrid {
            let indices = ops.onnx(
                "Unsqueeze",
                &[(&positions).into(), Input::Ints(&[1, 3])],
                &[],
            )?;
            let shape = ops.shape(&updates)?;
            let indices = ops.onnx("Expand", &[(&indices).into(), (&shape).into()], &[])?;
            ops.onnx(
                "ScatterElements",
                &[(&past).into(), (&indices).into(), (&updates).into()],
                &[("axis", Attribute::Int(2))],
            )?
        } else {
            let offset = ops.onnx(
                "Gather",
                &[(&positions).into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?;
            ops.onnx(
                "TensorScatter",
                &[(&past).into(), (&updates).into(), (&offset).into()],
                &[],
            )?
        };
        let mut fp32 = if caller_sized {
            let flat = ops.onnx("Squeeze", &[(&ids).into(), Input::Ints(&[0])], &[])?;
            ops.cast(&flat, DataType::Float32)?
        } else {
            let nonzero = ops.onnx("NonZero", &[(&ids).into()], &[])?;
            let indices = ops.onnx("Gather", &[(&nonzero).into(), Input::I64(0)], &[])?;
            ops.cast(&indices, DataType::Float32)?
        };
        let mut next_counter = None;
        if let Some(counter) = &counter {
            let offset = ops.cast(counter, DataType::Float32)?;
            fp32 = ops.add(&fp32, &offset)?;
            let dims = ops.shape(&ids)?;
            let count = ops.onnx("Gather", &[(&dims).into(), Input::Ints(&[1])], &[])?;
            next_counter = Some(ops.add(counter, &count)?);
        }
        let logit = ops.onnx("Unsqueeze", &[(&fp32).into(), Input::Ints(&[0, 2])], &[])?;
        let logits = ops.onnx(
            "Concat",
            &[(&logit).into(), (&logit).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        graph.output("present", &present)?;
        graph.output("logits", &logits)?;
        if let Some(next_counter) = next_counter {
            graph.output("next_counter", &next_counter)?;
        }
        let mut graph = graph.finish()?;
        graph.set_opset_import(String::new(), 29);
        let present = graph.outputs()[0];
        graph
            .value_mut(present)
            .set_tensor_facts(DataType::Float16, static_shape([1, 2, 8, 1]));
        if mixed {
            let logits = graph.outputs()[1];
            let neg =
                graph.create_named_value("scores", DataType::Float32, static_shape([1, 2, 2]));
            graph.insert_node(nxrt_ir::Node::new(
                NodeId(90),
                "Neg",
                vec![Some(logits)],
                vec![neg],
            ));
            graph.set_outputs(vec![present, neg]);
        }
        Ok(graph)
    }

    #[cfg(unix)]
    fn verify_fixture_decoder(
        plugin: Arc<nxrt_session::PluginExecutionProvider>,
        hybrid: bool,
    ) -> anyhow::Result<NativeDecodeSession> {
        verify_fixture_decoder_with_carry_kind(plugin, hybrid, StateKind::Recurrent, false)
    }

    #[cfg(unix)]
    pub(crate) fn compact_hybrid_verify_fixture()
    -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
        let (directory, plugin) = fixture_plugin(true, false)?;
        Ok((directory, verify_fixture_decoder(plugin, true)?))
    }

    #[cfg(target_os = "macos")]
    fn retained_fixture_resources() -> anyhow::Result<nxrt_ep_cpu::CpuMemoryResources> {
        use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
        use nxrt_memory_api::DeviceKey;
        use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryLedger};

        let manager = AllocationRegistry::new()?;
        let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64 << 20,
            0,
        )));
        let memory = CpuBufferMemory::governed(&manager, books)?;
        Ok(CpuMemoryResources::default().with_buffer_memory(memory)?)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fixed_slot_seeds_are_retained_at_configuration_and_reset() -> anyhow::Result<()> {
        let (_directory, mut decoder) = compact_hybrid_verify_fixture()?;
        // Exercise initialization with the resolved fixed-slot fact, without
        // changing the independent compact fixture's dispatch contract.
        decoder
            .state_bindings
            .ports
            .get_mut("past")
            .unwrap()
            .single_slot_alias = true;
        let original = Arc::clone(&decoder.past["past"]);
        let counter = Arc::clone(&decoder.past["counter"]);
        decoder.configure_retained_host_kv_allocator(retained_fixture_resources)?;

        let retained = Arc::clone(&decoder.past["past"]);
        let alignment = cpu::retained_cache_alignment()?;
        assert!(!Arc::ptr_eq(&retained, &original));
        assert!(Arc::ptr_eq(&decoder.past["counter"], &counter));
        assert_eq!(retained.try_as_host_bytes()?, original.try_as_host_bytes()?);
        assert!((retained.try_as_host_bytes()?.as_ptr() as usize).is_multiple_of(alignment));
        drop(retained);

        decoder.decode(&[2, 3], 0)?;
        let addresses = |decoder: &NativeDecodeSession| {
            ["past", "counter"].map(|name| decoder.past[name].as_bytes().as_ptr())
        };
        assert!(decoder.past["past"].retained_host_owner().is_some());
        let before = addresses(&decoder);
        let committed = decoder.past["past"].as_bytes().to_vec();
        let seed = std::mem::replace(
            &mut decoder
                .state_bindings
                .ports
                .get_mut("counter")
                .unwrap()
                .seed,
            SeedBytes::Elements(Tensor::from_i64(&[2], &[10, 11])?),
        );
        assert!(!decoder.try_reset_fixed_past_in_place()?);
        assert_eq!(decoder.past["past"].as_bytes(), committed);
        decoder
            .state_bindings
            .ports
            .get_mut("counter")
            .unwrap()
            .seed = seed;
        decoder.reset()?;
        assert_eq!(addresses(&decoder), before);
        assert_eq!(decoder.past["counter"].as_bytes(), &10i64.to_le_bytes());
        let reset = &decoder.past["past"];
        assert_eq!(decoder.current_len(), 0);
        assert_eq!(reset.try_as_host_bytes()?, original.try_as_host_bytes()?);
        assert!((reset.try_as_host_bytes()?.as_ptr() as usize).is_multiple_of(alignment));

        decoder.decode(&[2, 3], 0)?;
        let snapshot = Arc::clone(&decoder.past["counter"]);
        let previous = snapshot.as_bytes().to_vec();
        let before = addresses(&decoder);
        assert_ne!(previous, 10i64.to_le_bytes());
        decoder.reset()?;
        assert_eq!(snapshot.as_bytes(), previous);
        assert_ne!(addresses(&decoder)[0], before[0]);
        assert_eq!(decoder.past["counter"].as_bytes(), &10i64.to_le_bytes());
        assert_eq!(decoder.past["past"].as_bytes(), original.as_bytes());

        decoder.decode(&[2, 3], 0)?;
        let counter = decoder.past["counter"].as_bytes().to_vec();
        decoder.past["past"]
            .retained_host_owner()
            .unwrap()
            .invalidate_completion();
        assert!(!decoder.try_reset_fixed_past_in_place()?);
        assert!(decoder.past["past"].try_as_host_bytes().is_err());
        assert_eq!(decoder.past["counter"].as_bytes(), counter);
        assert_eq!(decoder.current_len(), 2);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn compact_retained_verify_fixture()
    -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
        let (directory, plugin) = fixture_plugin(true, true)?;
        let mut decoder =
            verify_fixture_decoder_with_carry_kind(plugin, true, StateKind::Recurrent, true)?;
        decoder.decode(&[2, 77, 77, 2], 0)?;
        // The compiled plan opted in, but this request has no registered owner.
        // An eager full-output dispatch would fail the fixture's draft sentinel.
        assert!(decoder.stage_cpu_verify_tail(&[77, 77], 4)?.is_none());
        assert_eq!(decoder.current_len(), 4);
        decoder.reset()?;
        decoder.declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
        decoder.configure_retained_host_kv_allocator(retained_fixture_resources)?;
        Ok((directory, decoder))
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn routed_retained_tail_preserves_history_on_failure_retry_and_partial_commit()
    -> anyhow::Result<()> {
        let (_dir, plugin) = fixture_with_placement(
            true,
            true,
            nxrt_session::plugin_interop::PluginPlacement::AllowCpuFallback,
        )?;
        let session = InferenceSession::builder()
            .model_graph(
                verify_fixture_graph(false, 2, VerifyGraph::RetainedWithCpuConsumer)?,
                Arc::default(),
            )
            .execution_provider(plugin)
            .build()?;
        let report = session
            .heterogeneous_placement_report()
            .context("expected the retained writer and a CPU logits consumer")?;
        assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
        assert!(
            session
                .allocate_retained_kv_tail(
                    "past",
                    "present",
                    "ids",
                    DataType::Float16,
                    [1, 2, 8, 1],
                    2
                )
                .is_err()
        );
        assert!(
            session
                .allocate_retained_kv_tail(
                    "past",
                    "present",
                    "positions",
                    DataType::Float16,
                    [1, 2, 8, 1],
                    4
                )
                .is_err()
        );
        let mut decoder = verify_decoder(session, false, StateKind::Recurrent, "scores")?;
        decoder.declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
        decoder.configure_retained_host_kv_allocator(retained_fixture_resources)?;
        decoder.decode(&[2, 3], 0)?;
        let snapshot = decoder.past.clone();
        let original = snapshot["past"].try_as_host_bytes()?.to_vec();
        // The same short destination cannot be used by ordinary execution,
        // or with a draft wider than the actual loan. Neither may write.
        let mut short = decoder.session.allocate_retained_kv_tail(
            "past",
            "present",
            "positions",
            DataType::Float16,
            [1, 2, 8, 1],
            1,
        )?;
        short.write_bytes(0, &[0xa5; 4])?;
        let ids = nxrt_session::Tensor::from_i64(&[1, 2], &[77, 4])?;
        let positions = nxrt_session::Tensor::from_i64(&[1, 2], &[2, 3])?;
        let inputs = [
            ("ids", ids.borrow_host()?),
            ("positions", positions.borrow_host()?),
            ("past", snapshot["past"].borrow_host()?),
        ];
        let error = decoder
            .session
            .run_host_inputs_with_device_bindings(&inputs, std::slice::from_mut(&mut short))
            .unwrap_err();
        assert!(
            error.to_string().contains("port 'present' expects"),
            "{error}"
        );
        let error = decoder
            .session
            .run_host_inputs_with_retained_kv_tails(
                &inputs,
                std::slice::from_mut(&mut short),
                &[("past", "present")],
                "positions",
            )
            .unwrap_err();
        assert!(error.to_string().contains("exact draft shape"), "{error}");
        assert_eq!(short.read_bytes_range(0, 4)?, [0xa5; 4]);
        let Err(error) = decoder.stage_cpu_verify_tail(&[99, 4], 2) else {
            bail!("the retained writer must reject the injected failure")
        };
        assert!(
            format!("{error:#}").contains("retained fixture failed before publication"),
            "{error:#}"
        );
        assert_eq!(decoder.current_len(), 2);
        assert_eq!(snapshot["past"].try_as_host_bytes()?, original);

        // Token 77 rejects any materialization of the full KV output.
        let (scores, stage) = decoder
            .stage_cpu_verify_tail(&[77, 4], 2)?
            .context("expected compact output")?;
        assert_eq!(scores[0][0], -(3 * 0x3c00 + 2 + 3 + 77) as f32);
        assert_eq!(scores[1][1], -(4 * 0x4000 + 2 + 3 + 77 + 4) as f32);
        decoder.finish_cpu_verify_tail(stage, 1)?;
        assert_eq!(decoder.current_len(), 3);
        assert_eq!(snapshot["past"].try_as_host_bytes()?, original);
        let (next, stage) = decoder
            .stage_cpu_verify_tail(&[77, 5], 3)?
            .context("expected the accepted prefix to remain registered")?;
        assert_eq!(next[0][1], -(4 * 0x4000 + 2 + 3 + 77 + 77) as f32);
        decoder.finish_cpu_verify_tail(stage, 0)?;
        assert_eq!(decoder.current_len(), 3);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn compact_retained_kv_keeps_snapshot_and_can_verify_after_partial_commit() -> anyhow::Result<()>
    {
        let (_directory, mut decoder) = compact_retained_verify_fixture()?;
        decoder.decode(&[2, 77, 77, 2], 0)?;
        let saved = decoder.past.clone();
        let original = saved["past"].try_as_host_bytes()?.to_vec();
        let draft = [77, 4, 5];
        let (_, stage) = decoder
            .stage_cpu_verify_tail(&draft, 4)?
            .context("retained fixture must stage its registered history")?;
        // Two accepted rows force recurrent replay with a rollback owner.
        decoder.finish_cpu_verify_tail(stage, 2)?;
        assert_eq!(decoder.current_len(), 6);
        assert_eq!(saved["past"].try_as_host_bytes()?, original);
        let (actual, stage) = decoder.stage_cpu_verify_tail(&[6], 6)?.context(
            "a committed copy-on-write version must stay registered for the next window",
        )?;
        decoder.finish_cpu_verify_tail(stage, 0)?;
        decoder.reset()?;
        decoder.decode(&[2, 77, 77, 2], 0)?;
        decoder.decode(&[77], 4)?;
        decoder.decode(&[4], 5)?;
        let clean = decoder.decode(&[6], 6)?;
        assert_eq!(actual[0].len(), clean[0].len());
        assert!(
            actual[0]
                .iter()
                .zip(&clean[0])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Ok(())
    }

    #[cfg(unix)]
    fn verify_fixture_decoder_with_carry_kind(
        plugin: Arc<nxrt_session::PluginExecutionProvider>,
        hybrid: bool,
        carry_kind: StateKind,
        caller_sized: bool,
    ) -> anyhow::Result<NativeDecodeSession> {
        let session = InferenceSession::builder()
            .model_graph(
                verify_fixture_graph(
                    hybrid,
                    2,
                    if caller_sized {
                        VerifyGraph::Retained
                    } else {
                        VerifyGraph::KernelSized
                    },
                )?,
                Arc::new(nxrt_loader::WeightStore::default()),
            )
            .execution_provider(plugin)
            .build()?;
        let partition = fixed_kv_partition(&session, "past", "present", "positions", false, false)
            .with_context(|| {
                let describe = |graph: &Graph| {
                    graph.nodes().values().map(|node| {
                        let names = |value| graph.value(value).name.as_deref().unwrap_or("unnamed");
                        format!("{}({:?}) -> {:?}", node.op_type,
                            node.inputs().iter().flatten().copied().map(names).collect::<Vec<_>>(),
                            node.outputs().iter().flatten().copied().map(names).collect::<Vec<_>>())
                    }).collect::<Vec<_>>()
                };
                format!("the fixture must have an isolated, positions-indexed compiled KV update: outer {:?}, body {:?}",
                    describe(session.graph()),
                    session.whole_native_graph().into_iter().flat_map(|g| g.nodes().values()).filter_map(nxrt_session::plugin_interop::plugin_shape_graph).map(describe).collect::<Vec<_>>())
            })?;
        assert_eq!(
            nxrt_session::plugin_interop::plugin_host_kv_tail_rows(
                partition,
                "past",
                "present",
                "positions"
            ),
            (!caller_sized).then_some(3)
        );
        assert_eq!(
            nxrt_session::plugin_interop::plugin_host_retained_kv_tail_rows(
                partition,
                "past",
                "present",
                "positions",
            ),
            caller_sized.then_some(3),
        );
        verify_decoder(session, hybrid, carry_kind, "logits")
    }

    #[cfg(unix)]
    fn verify_decoder(
        session: InferenceSession,
        hybrid: bool,
        carry_kind: StateKind,
        logits: &str,
    ) -> anyhow::Result<NativeDecodeSession> {
        use nxrt_metadata::{
            BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStateInitializerOrigin,
            DecoderStatePort, ScalarValue, StateAliasing, StatePortRole, TensorContract,
        };
        let contract = TensorContract {
            dtype: "float16".into(),
            shape: [1, 2, 8, 1]
                .into_iter()
                .map(TensorDimension::Fixed)
                .collect(),
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: 0 },
            padding: vec![],
        };
        let mut io = DecoderAbi {
            token_input: Some("ids".into()),
            position_ids_input: Some("positions".into()),
            logits_output: Some(logits.into()),
            kv_ownership: Some(KvOwnership::Owned),
            kv_inputs: Some(vec!["past".into()]),
            kv_outputs: Some(vec!["present".into()]),
            state_groups: vec![DecoderStateGroup {
                name: "fixed-key".into(),
                kind: StateKind::FullAttention,
                update: Some(StateUpdate::Replace),
                sequence_axis: None,
                retention: None,
                compression: None,
                extension: None,
                layout: if carry_kind == StateKind::FullAttention {
                    "head_major_bnsh".into()
                } else {
                    "bnsh".into()
                },
                aliasing: StateAliasing::Forbidden,
                reuse: Default::default(),
                recovery: Default::default(),
                quantization: None,
                ports: vec![DecoderStatePort {
                    input: "past".into(),
                    output: "present".into(),
                    contract: contract.clone(),
                    batch_axis: Some(0),
                    recurrence: ShapeRecurrence::Invariant,
                    maximum_extent: None,
                    role: Some(StatePortRole::Key),
                    layer: Some(0),
                    initializer: Some(DecoderStateInitializer {
                        origin: DecoderStateInitializerOrigin::Literal,
                        contract,
                        value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                    }),
                }],
            }],
            ..Default::default()
        };
        if hybrid {
            use nxrt_metadata::{
                BatchLayout, DecoderStateGroup, DecoderStateInitializer,
                DecoderStateInitializerOrigin, DecoderStatePort, ScalarValue, StateAliasing,
                StatePortRole, TensorContract,
            };
            let contract = TensorContract {
                dtype: "int64".into(),
                shape: vec![TensorDimension::Fixed(1)],
                optional: false,
                batch_layout: BatchLayout::Shared,
                padding: vec![],
            };
            io.state_pairs = Some(vec![nxrt_metadata::LoopStatePair {
                input: "counter".into(),
                output: "next_counter".into(),
            }]);
            io.state_groups.push(DecoderStateGroup {
                name: "counter".into(),
                kind: carry_kind,
                update: Some(StateUpdate::Replace),
                sequence_axis: None,
                retention: None,
                compression: None,
                extension: None,
                layout: if carry_kind == StateKind::Recurrent {
                    "scalar_counter".into()
                } else {
                    "bnsh".into()
                },
                aliasing: StateAliasing::Forbidden,
                reuse: Default::default(),
                recovery: Default::default(),
                quantization: None,
                ports: vec![DecoderStatePort {
                    input: "counter".into(),
                    output: "next_counter".into(),
                    contract: contract.clone(),
                    batch_axis: None,
                    recurrence: ShapeRecurrence::Invariant,
                    maximum_extent: None,
                    role: (carry_kind == StateKind::FullAttention).then_some(StatePortRole::Value),
                    layer: Some(0),
                    initializer: Some(DecoderStateInitializer {
                        origin: DecoderStateInitializerOrigin::Literal,
                        contract,
                        value: LiteralValue::Scalar(ScalarValue::Integer(10)),
                    }),
                }],
            });
        }

        NativeDecodeSession::from_session_with_io(session, &io)
    }

    #[cfg(unix)]
    #[test]
    fn compact_host_verify_declines_mixed_attention_bindings() -> anyhow::Result<()> {
        let (_directory, plugin) = fixture_plugin(true, false)?;
        let mut decoder =
            verify_fixture_decoder_with_carry_kind(plugin, true, StateKind::FullAttention, false)?;
        assert!(matches!(
            decoder.state_bindings.get("past").unwrap().verify_state,
            VerifyState::CompactKv(3, VerifyOutputPolicy::KernelSized)
        ));
        assert!(matches!(
            decoder.state_bindings.get("counter").unwrap().verify_state,
            VerifyState::Unsupported
        ));
        decoder.decode(&[1, 2], 0)?;
        let before = decoder.past.clone();
        assert!(decoder.stage_cpu_verify_tail(&[3, 4], 2)?.is_none());
        assert_eq!(decoder.current_len(), 2);
        for (name, owner) in &before {
            assert!(Arc::ptr_eq(owner, &decoder.past[name]));
        }
        assert_eq!(decoder.decode_verify(&[3, 4], 2)?.len(), 2);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn compact_scatter_elements_requires_exact_index_coverage() -> anyhow::Result<()> {
        for (heads, expected) in [(1, false), (2, true)] {
            let graph = verify_fixture_graph(true, heads, VerifyGraph::KernelSized)?;
            let past = graph
                .inputs()
                .iter()
                .copied()
                .find(|&id| graph.value(id).name.as_deref() == Some("past"))
                .unwrap();
            let present = graph.outputs()[0];
            assert_eq!(
                fixed_kv_body(&graph, &graph, past, present, "positions", false, false).is_some(),
                expected
            );
            if expected {
                let mut graph = graph;
                let scatter = graph.node(graph.value(present).producer().unwrap());
                let indices = scatter.inputs()[1].unwrap();
                let updates = scatter.inputs()[2].unwrap();
                let expand_id = graph.value(indices).producer().unwrap();
                let expand = graph.node(expand_id);
                let original_target = expand.inputs()[1];
                let unsqueeze =
                    graph.node(graph.value(expand.inputs()[0].unwrap()).producer().unwrap());
                let axes = unsqueeze.inputs()[1].unwrap();
                let shape_id = graph.value(original_target.unwrap()).producer().unwrap();
                let update_shape = graph.value(updates).tensor_shape().unwrap().clone();
                let equivalent = graph.create_value(DataType::Float32, update_shape);
                graph.replace_input(shape_id, 0, Some(equivalent));
                assert!(
                    fixed_kv_body(&graph, &graph, past, present, "positions", false, false)
                        .is_none()
                );
                assert!(
                    fixed_kv_body(&graph, &graph, past, present, "positions", false, true)
                        .is_some()
                );
                let narrow =
                    graph.create_value(DataType::Float16, nxrt_ir::static_shape([1, 1, 2, 2]));
                graph.replace_input(shape_id, 0, Some(narrow));
                assert!(
                    fixed_kv_body(&graph, &graph, past, present, "positions", false, true)
                        .is_none()
                );
                graph.replace_input(shape_id, 0, Some(updates));
                let target = graph.create_value(DataType::Int64, nxrt_ir::static_shape([4]));
                graph.replace_input(expand_id, 1, Some(target));
                assert!(
                    fixed_kv_body(&graph, &graph, past, present, "positions", false, false)
                        .is_none()
                );
                graph.replace_input(expand_id, 1, original_target);
                graph.set_initializer(
                    axes,
                    nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                        DataType::Int64,
                        vec![2],
                        [2i64, 3].into_iter().flat_map(i64::to_le_bytes).collect(),
                    ))),
                );
                assert!(
                    fixed_kv_body(&graph, &graph, past, present, "positions", false, false)
                        .is_none()
                );
            }
        }
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn compact_host_verify_publishes_only_the_accepted_prefix() -> anyhow::Result<()> {
        let (_directory, plugin) = fixture_plugin(true, false)?;
        let draft = [77, 4, 5];
        for accepted in [0, 2, 3] {
            let mut staged = verify_fixture_decoder(plugin.clone(), false)?;
            let mut clean = verify_fixture_decoder(plugin.clone(), false)?;
            staged.decode(&[1, 2], 0)?;
            clean.decode(&[1, 2], 0)?;
            let original = staged.past["past"].try_as_host_bytes()?.to_vec();
            let retained = (accepted == 2).then(|| staged.past.clone());
            let original_address = staged.past["past"].as_bytes().as_ptr();
            let (rows, tail) = staged.stage_cpu_verify_tail(&draft, 2)?.context(
                "the fixture rejects full verification and must admit its compact contract",
            )?;
            assert_eq!(staged.current_len(), 2);
            assert_eq!(staged.past["past"].try_as_host_bytes()?, original);
            for (index, token) in draft.iter().copied().enumerate().take(accepted) {
                let reference = clean.decode(&[token], 2 + index)?;
                assert!(
                    rows[index]
                        .iter()
                        .zip(&reference[0])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            staged.finish_cpu_verify_tail(tail, accepted)?;
            assert_eq!(staged.current_len(), 2 + accepted);
            assert_eq!(
                staged.past["past"].try_as_host_bytes()?,
                clean.past["past"].try_as_host_bytes()?
            );
            if let Some(retained) = retained {
                assert_eq!(retained["past"].try_as_host_bytes()?, original);
            } else {
                assert_eq!(staged.past["past"].as_bytes().as_ptr(), original_address);
            }
            let expected = clean.decode(&[6], 2 + accepted)?;
            let actual = staged.decode(&[6], 2 + accepted)?;
            assert!(
                actual[0]
                    .iter()
                    .zip(&expected[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let mut staged = verify_fixture_decoder(plugin, false)?;
        staged.decode(&[1, 2], 0)?;
        let original = staged.past["past"].try_as_host_bytes()?.to_vec();
        assert!(staged.stage_cpu_verify_tail(&[3, 4, 5, 6], 2)?.is_none());
        let Err(error) = staged.stage_cpu_verify_tail(&[99, 4], 2) else {
            bail!("fixture should fail after obtaining and writing the compact output");
        };
        assert!(format!("{error:#}").contains("fixture failed after writing compact candidates"));
        assert_eq!(staged.current_len(), 2);
        assert_eq!(staged.past["past"].try_as_host_bytes()?, original);
        let retained = staged.past.clone();
        assert_eq!(staged.decode_verify(&[3, 4, 5, 6], 2)?.len(), 4);
        assert_eq!(retained["past"].try_as_host_bytes()?, original);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn tiered_import_preserves_in_place_append_undo() -> anyhow::Result<()> {
        let (_directory, plugin) = fixture_plugin(true, false)?;
        let mut active = verify_fixture_decoder(plugin.clone(), true)?;
        let mut peer = verify_fixture_decoder(plugin, true)?;
        active.decode(&[1, 2], 0)?;
        peer.decode(&[1, 2, 3, 4], 0)?;
        // Model the resolved alias properties after the plugin forwards.
        // No kernel is dispatched with these test-only permissions.
        for decoder in [&mut active, &mut peer] {
            let kv = decoder.state_bindings.ports.get_mut("past").unwrap();
            kv.single_slot_alias = true;
            kv.multi_slot_alias = Some(MultiSlotAlias::FixedRows(2));
            decoder.kv_dirty_rows = decoder.current_len();
        }
        let governor = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new(0, 1 << 20, 0),
        );
        let (block, _lease) = peer.export_tiered_prefix_block(None, Some("hybrid"), &governor)?;
        let before = active.past["past"].as_bytes().to_vec();
        let counter = active.past["counter"].as_bytes().to_vec();
        let address = active.past["past"].as_bytes().as_ptr();
        let mut undo = active.capture_host_past_checkpoint().unwrap();
        assert!(undo.full_past().is_none());
        let err = peer
            .import_tiered_prefix_block(&block, None, Some(&mut undo))
            .unwrap_err();
        assert!(err.to_string().contains("original append boundary"));

        let scope = crate::ProcessorAllocationScope::standalone(1 << 20);
        active.bind_semantic_payload_scope(scope.clone())?;
        let pressure =
            scope.reserve_external(1 << 20, crate::ProcessorAllocationRole::SemanticState)?;
        let refused = active
            .import_tiered_prefix_block(&block, None, Some(&mut undo))
            .unwrap_err();
        assert!(refused.is::<nxrt_memory_api::MemoryError>(), "{refused:#}");
        assert!(undo.full_past().is_none());
        assert_eq!(active.current_len(), 2);
        assert_eq!(active.past["past"].as_bytes().as_ptr(), address);
        assert_eq!(active.past["counter"].as_bytes(), counter);
        drop(pressure);

        active.import_tiered_prefix_block(&block, None, Some(&mut undo))?;
        assert!(undo.full_past().is_some());
        assert_eq!(active.current_len(), 4);
        assert_eq!(active.past["past"].as_bytes(), peer.past["past"].as_bytes());
        active.restore_host_past_checkpoint(undo)?;
        assert_eq!(active.current_len(), 2);
        assert_eq!(active.past["past"].as_bytes().as_ptr(), address);
        assert_eq!(active.past["past"].as_bytes(), before);
        assert_eq!(active.past["counter"].as_bytes(), counter);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn compact_host_verify_replays_hybrid_state_atomically() -> anyhow::Result<()> {
        let (_directory, plugin) = fixture_plugin(true, false)?;
        let mut staged = verify_fixture_decoder(plugin.clone(), true)?;
        let mut clean = verify_fixture_decoder(plugin, true)?;
        staged.decode(&[1, 2], 0)?;
        clean.decode(&[1, 2], 0)?;
        let failed_draft = [77, 99, 5];
        let (_, tail) = staged
            .stage_cpu_verify_tail(&failed_draft, 2)?
            .context("hybrid verify should stage KV and whole replacement state")?;
        let error = staged.finish_cpu_verify_tail(tail, 2).unwrap_err();
        assert!(format!("{error:#}").contains("fixture failed after writing compact candidates"));
        assert_eq!(staged.current_len(), 2);
        for name in ["past", "counter"] {
            assert_eq!(staged.past[name].as_bytes(), clean.past[name].as_bytes());
        }
        let draft = [77, 4, 5];
        let (_, tail) = staged
            .stage_cpu_verify_tail(&draft, 2)?
            .context("hybrid decoder should still admit compact KV after a completed failure")?;
        staged.finish_cpu_verify_tail(tail, 2)?;
        for (index, &token) in draft[..2].iter().enumerate() {
            clean.decode(&[token], 2 + index)?;
        }
        for name in ["past", "counter"] {
            assert_eq!(staged.past[name].as_bytes(), clean.past[name].as_bytes());
        }
        let actual = staged.decode(&[6], 4)?;
        let expected = clean.decode(&[6], 4)?;
        assert_eq!(
            actual[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn compact_single_accepted_replay_preserves_only_unique_history_addresses() -> anyhow::Result<()>
    {
        let (_directory, plugin) = fixture_plugin(true, false)?;
        for shared in [false, true] {
            let mut decoder = verify_fixture_decoder(plugin.clone(), true)?;
            decoder.decode(&[1, 2], 0)?;
            let bytes = decoder.past["past"].as_bytes();
            let address = bytes.as_ptr();
            let before = bytes.to_vec();
            let retained = shared
                .then(|| decoder.snapshot_recurrent_state())
                .transpose()?;
            let (_, staged) = decoder.stage_cpu_verify_tail(&[77, 4], 2)?.unwrap();
            decoder.finish_cpu_verify_tail(staged, 1)?;
            assert_eq!(decoder.current_len(), 3);
            assert_eq!(decoder.past["past"].as_bytes().as_ptr() == address, !shared);
            assert_ne!(decoder.past["past"].as_bytes(), before);
            if let Some(retained) = retained {
                let host = retained.host.context("fixture needs a Host snapshot")?;
                assert_eq!(host["past"].as_bytes().as_ptr(), address);
                assert_eq!(host["past"].as_bytes(), before);
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn fixed_dynamic_tensor_scatter_requires_matching_rows_and_full_heads() -> anyhow::Result<()> {
        let (_dir, plugin) = fixture_plugin(true, false)?;
        let session = InferenceSession::builder()
            .model_graph(
                verify_fixture_graph(false, 2, VerifyGraph::KernelSized)?,
                Arc::new(nxrt_loader::WeightStore::default()),
            )
            .execution_provider(plugin)
            .build()?;
        assert!(fixed_multi_slot_partition(&session, "past", "present", "positions").is_some());
        assert!(fixed_multi_slot_partition(&session, "past", "present", "ids").is_none());
        let mut graph = verify_fixture_graph(false, 2, VerifyGraph::KernelSized)?;
        let past = graph.inputs()[2];
        let positions = graph.inputs()[1];
        let present = graph.outputs()[0];
        let valid =
            |g: &Graph| fixed_kv_body(g, g, past, present, "positions", false, false).is_some();
        assert!(valid(&graph));
        graph.value_mut(positions).set_shape(static_shape([1, 2]));
        assert!(!valid(&graph));
        let mut graph = verify_fixture_graph(false, 2, VerifyGraph::KernelSized)?;
        graph.value_mut(past).set_shape(static_shape([1, 1, 8, 1]));
        assert!(!valid(&graph));
        Ok(())
    }

    #[test]
    fn fixed_slot_tensor_scatter_checks_the_actual_write_extent_and_mode() {
        for (rows, axis, mode, index, opset, expected) in [
            (1, Some(2), Some("linear"), 0_i64, 29, true),
            (1, Some(-2), None, 0, 24, true),
            (1, None, None, 0, 24, true),
            (1, None, None, 0, 23, false),
            (1, Some(1), None, 0, 29, false),
            (2, None, None, 0, 29, false),
            (1, None, Some("circular"), 0, 29, false),
            (1, None, None, 1, 29, false),
        ] {
            let mut body = Graph::new();
            body.set_opset_import(String::new(), opset);
            let past = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
            let present = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
            let positions =
                body.create_named_value("positions", DataType::Int64, static_shape([1, 1]));
            let first = body.create_value(DataType::Int64, static_shape([]));
            body.set_initializer(
                first,
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![],
                    index.to_le_bytes().to_vec(),
                ))),
            );
            let offset = body.create_value(DataType::Int64, static_shape([1]));
            let update = body.create_value(DataType::Float16, static_shape([1, 2, rows, 4]));
            body.add_input(past);
            body.add_input(positions);
            body.add_input(update);
            body.add_output(present);
            let gather = Node::new(
                NodeId(0),
                "Gather",
                vec![Some(positions), Some(first)],
                vec![offset],
            );
            let gather = body.insert_node(gather);
            let mut scatter = Node::new(
                NodeId(1),
                "TensorScatter",
                vec![Some(past), Some(update), Some(offset)],
                vec![present],
            );
            if let Some(axis) = axis {
                scatter
                    .attributes
                    .insert("axis".into(), Attribute::Int(axis));
            }
            if let Some(mode) = mode {
                scatter
                    .attributes
                    .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
            }
            body.insert_node(scatter);
            for axis in [1, -1, -2, 3] {
                body.node_mut(gather)
                    .attributes_mut()
                    .insert("axis".into(), Attribute::Int(axis));
                assert_eq!(
                    fixed_slot_body(&body, past, present, "positions").is_some(),
                    expected && matches!(axis, 1 | -1)
                );
            }
        }
    }
}
