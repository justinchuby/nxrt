use super::*;

pub(super) struct OwnedZeroOperand {
    pub(super) entry: usize,
    pub(super) input: usize,
    pub(super) value: nxrt_ir::ValueId,
}

impl OwnedZeroOperand {
    pub(super) fn new(
        entry: usize,
        input: usize,
        routed_inputs: &[Option<nxrt_ir::ValueId>],
        owned: &[nxrt_ir::ValueId],
    ) -> Result<Self, String> {
        let value = routed_inputs
            .get(input)
            .copied()
            .flatten()
            .filter(|value| owned.contains(value))
            .ok_or_else(|| {
                format!(
                    "recording entry {entry} input {input} must be its exact non-overridable initializer; bind the compiled Weight operand"
                )
            })?;
        Ok(Self {
            entry,
            input,
            value,
        })
    }

    pub(super) fn verify(
        &self,
        weights: &[crate::graph_reader::BorrowedWeight<'_>],
    ) -> Result<usize, String> {
        // The adapter binds Weight slots in this exact borrowed order.
        let (slot, weight) = weights
            .iter()
            .enumerate()
            .find(|(_, weight)| weight.id == self.value)
            .ok_or_else(|| {
                format!(
                    "recording entry {} input {} is missing its exact immutable Host scalar; expose the original initializer storage",
                    self.entry, self.input
                )
            })?;
        if weight.dtype != DataType::Int64
            || !weight.dims.is_empty()
            || weight.bytes != [0; size_of::<i64>()]
        {
            return Err(format!(
                "recording entry {} input {} requires a rank-zero INT64 zero; use the canonical scalar initializer",
                self.entry, self.input
            ));
        }
        Ok(slot)
    }

    pub(super) fn verify_route(
        &self,
        routing: &crate::compute::SubgraphRouting,
        weight: usize,
    ) -> Result<(), String> {
        if !matches!(
            routing.input_sources.get(self.entry).and_then(|ports| ports.get(self.input)),
            Some(crate::compute::NodeInputSource::Weight(slot)) if *slot == weight
        ) {
            return Err(format!(
                "recording entry {} input {} is not routed to its verified immutable Weight slot; recompile the exact region",
                self.entry, self.input
            ));
        }
        Ok(())
    }
}

pub(super) struct OwnedShapeOperand {
    pub(super) target: OwnedZeroOperand,
    pub(super) expected: Vec<i64>,
}

impl OwnedShapeOperand {
    pub(super) fn collect(
        entry: usize,
        requested: &[nxrt_ep_api::device_recording::OwnedI64Shape],
        inputs: &[Option<nxrt_ir::ValueId>],
        owned: &[nxrt_ir::ValueId],
    ) -> Result<Vec<Self>, String> {
        use nxrt_ep_api::device_recording::{
            OWNED_I64_SHAPE_ELEMENT_LIMIT, OWNED_I64_SHAPE_OPERAND_LIMIT,
        };
        if requested.len() > OWNED_I64_SHAPE_OPERAND_LIMIT {
            return Err(format!(
                "recording entry {entry} requested too many shape operands; use bounded exact shape operands"
            ));
        }
        let mut seen = std::collections::HashSet::new();
        requested.iter().map(|operand| {
            if !(1..=OWNED_I64_SHAPE_ELEMENT_LIMIT).contains(&operand.expected.len()) {
                return Err(format!(
                    "recording entry {entry} input {} needs between one and {OWNED_I64_SHAPE_ELEMENT_LIMIT} expected INT64 values",
                    operand.input,
                ));
            }
            let target = OwnedZeroOperand::new(entry, operand.input, inputs, owned)?;
            if target.value != operand.value || !seen.insert(operand.input) {
                return Err(format!(
                    "recording entry {entry} input {} must preserve one exact certified initializer ID {:?}; recompile the original closed region",
                    operand.input, operand.value,
                ));
            }
            Ok(Self { target, expected: operand.expected.clone() })
        }).collect()
    }

    pub(super) fn verify(
        &self,
        weights: &[crate::graph_reader::BorrowedWeight<'_>],
    ) -> Result<usize, String> {
        let (slot, weight) = weights.iter().enumerate()
            .find(|(_, weight)| weight.id == self.target.value)
            .ok_or_else(|| format!(
                "recording entry {} input {} is missing its exact immutable INT64 initializer {:?}; expose the original initializer storage",
                self.target.entry, self.target.input, self.target.value,
            ))?;
        if weight.dtype != DataType::Int64
            || weight.dims != [self.expected.len()]
            || weight.bytes.len() != std::mem::size_of_val(self.expected.as_slice())
            || !weight
                .bytes
                .chunks_exact(size_of::<i64>())
                .zip(&self.expected)
                .all(|(bytes, value)| bytes == value.to_ne_bytes())
        {
            return Err(format!(
                "recording entry {} input {} initializer {:?} must be INT64 [{}] containing {:?}; restore the original shape operand",
                self.target.entry,
                self.target.input,
                self.target.value,
                self.expected.len(),
                self.expected,
            ));
        }
        Ok(slot)
    }
}

/// Which inputs of `node` are session-lifetime constants.
///
/// A node input that ORT lists as a *constant* initializer is a weight: ORT
/// owns the buffer, materializes it once at session creation and cannot change
/// it between `Run` calls. An IR>=4 initializer that also appears as a graph
/// input is only a default value the caller may override per `Run`, and is
/// deliberately not in that set (see `read_constant_initializer_names`). That is the
/// contract
/// [`nxrt_ep_api::kernel::Kernel::set_constant_inputs`] expresses, and
/// several kernels use it to decide whether a prepack may be built once and
/// kept in the kernel instance (which lives as long as the session) instead of
/// rebuilt on every call. `MatMulNBits` goes further and gates its MLAS SQNBit
/// path on the same flag, so leaving it false does not merely repeat work — it
/// selects a different, slower kernel.
///
/// The producer/`is_graph_input` test used elsewhere in this file cannot be
/// reused here. It is correct for the whole-model graph at capability time,
/// but ORT hands a *fused node's* subgraph over with the initializers it kept
/// inside listed as graph inputs of that subgraph, so at Compile time every
/// weight looks like an activation. `Graph_GetInitializers` still distinguishes
/// them, which is why the flags are keyed by name against that set — filtered
/// to the entries `ValueInfo_IsConstantInitializer` accepts, because
/// `Graph_GetInitializers` also lists IR>=4 defaults the caller may replace.
///
/// Absent optional inputs and unnamed values are never constant: there is
/// nothing to cache and nothing to key a cache on.
pub(super) fn constant_input_flags(
    graph: &nxrt_ir::Graph,
    inputs: &[Option<nxrt_ir::ValueId>],
    constant_initializer_names: &std::collections::HashSet<String>,
) -> Vec<bool> {
    inputs
        .iter()
        .map(|input| {
            input.is_some_and(|value| {
                graph
                    .value(value)
                    .name
                    .as_deref()
                    .is_some_and(|name| constant_initializer_names.contains(name))
            })
        })
        .collect()
}

/// Whether every present input of `node` can be routed by the fused-subgraph
/// compile path (`build_subgraph_routing`).
///
/// That path threads a node input only when the value is a graph input or is
/// produced by another node in the graph. A value with no producer that is not
/// a graph input is a weight *initializer* (or other constant ORT keeps inside
/// the subgraph); the routing table has no ORT input index or intermediate
/// buffer for it and would decline the whole subgraph at Compile time. Gating
/// such nodes out at capability time keeps them out of every convex claim so
/// ORT partitions around them and the session still builds.
///
/// This intentionally mirrors `build_subgraph_routing`'s per-input decision so
/// the claim-time predicate and the compile-time router agree by construction.
pub(super) fn node_inputs_all_routable(view: &nxrt_ir::GraphView<'_>, node: NodeIndex) -> bool {
    view.node_inputs(node)
        .iter()
        .flatten()
        .all(|&input| view.producer(input).is_some() || view.value(input).is_graph_input())
}

/// Keep interspersed CPU/GPU partitions opt-in while they can hang (#982).
pub(super) fn partial_gpu_claim_enabled() -> bool {
    parse_bool_flag(
        std::env::var("NXRT_PLUGIN_PARTIAL_GPU_CLAIM")
            .ok()
            .as_deref(),
    )
}

/// Parse a boolean environment flag: truthy for `1`, `true`, `yes`, or `on`
/// (case-insensitive, surrounding whitespace ignored); falsy otherwise,
/// including unset, empty, `0`, and `false`.
pub(super) fn parse_bool_flag(value: Option<&str>) -> bool {
    match value {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Build boundary routing for a compiled partition of any node count.
///
/// Determines which node inputs come from ORT kernel-context inputs (graph inputs)
/// vs. intermediate buffers, and which outputs go to ORT outputs vs. buffers.
pub(in super::super) fn build_subgraph_routing(
    view: &nxrt_ir::GraphView<'_>,
    graph: &nxrt_ir::Graph,
    weights: &std::collections::HashMap<nxrt_ir::ValueId, usize>,
) -> Option<crate::compute::SubgraphRouting> {
    use crate::compute::{NodeInputSource, NodeOutputSink};
    use std::collections::HashMap;

    // Build maps: ValueId → ORT input/output index.
    let input_index: HashMap<nxrt_ir::ValueId, usize> = graph
        .inputs()
        .iter()
        .enumerate()
        .map(|(i, &vid)| (vid, i))
        .collect();

    let output_index: HashMap<nxrt_ir::ValueId, usize> = graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(i, &vid)| (vid, i))
        .collect();

    // Map ValueId → buffer index for intermediate values.
    let mut produced: HashMap<nxrt_ir::ValueId, NodeInputSource> = HashMap::new();
    let mut next_buffer = 0usize;

    let nodes: Vec<_> = view.nodes().collect();

    let mut input_sources: Vec<Vec<NodeInputSource>> = Vec::with_capacity(nodes.len());
    let mut output_sinks: Vec<Vec<NodeOutputSink>> = Vec::with_capacity(nodes.len());

    let captures = graph.captured_inputs_by_node();
    for &node_idx in &nodes {
        // Build input sources.
        let node = view.node(node_idx);
        let node_inputs =
            node.inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied());
        let mut sources = Vec::with_capacity(node_inputs.len());
        for input_slot in node_inputs {
            match input_slot {
                Some(val_idx) => {
                    let vid = val_idx;
                    if let Some(&weight) = weights.get(&vid) {
                        sources.push(NodeInputSource::Weight(weight));
                    } else if let Some(&ort_idx) = input_index.get(&vid) {
                        sources.push(NodeInputSource::Ort(ort_idx));
                    } else {
                        // Only previously produced values can be consumed here.
                        sources.push(produced.get(&vid)?.clone());
                    }
                }
                None => {
                    sources.push(NodeInputSource::Absent);
                }
            }
        }
        input_sources.push(sources);

        // Build output sinks.
        let node_outputs = view.node_outputs(node_idx);
        let mut sinks = Vec::with_capacity(node_outputs.len());
        for &slot in node_outputs {
            let Some(val_idx) = slot else {
                // Absent optional output — no buffer needed; scratch-allocated
                // at compute time via absent_output_slots.
                sinks.push(NodeOutputSink::Absent);
                continue;
            };
            let vid = view.value_id(val_idx);
            if let Some(&ort_idx) = output_index.get(&vid) {
                produced.insert(vid, NodeInputSource::OrtOutput(ort_idx));
                sinks.push(NodeOutputSink::Ort(ort_idx));
            } else {
                // Intermediate — assign a buffer.
                let buf_idx = next_buffer;
                next_buffer += 1;
                produced.insert(vid, NodeInputSource::Buffer(buf_idx));
                sinks.push(NodeOutputSink::Buffer(buf_idx));
            }
        }
        output_sinks.push(sinks);
    }

    Some(crate::compute::SubgraphRouting {
        input_sources,
        output_sinks,
        num_intermediate_buffers: next_buffer,
    })
}
