//! Shape specialization, physical ports and retained executable state.
use super::*;
pub(super) fn mapped_weight_slots(graph: &Graph) -> Vec<usize> {
    graph
        .inputs()
        .iter()
        .enumerate()
        .filter_map(|(slot, &id)| {
            (graph.initializers().contains_key(&id)
                || matches!(
                    graph.value(id).dtype(),
                    DataType::Uint8
                        | DataType::Uint32
                        | DataType::BFloat16
                        | DataType::Float16
                        | DataType::Float8E4M3FN
                ))
            .then_some(slot)
        })
        .collect()
}

/// Discover fixed-capacity axis-2 `ScatterElements` / `TensorScatter` state pairs
/// `(in_slot, out_slot, slot_input)` in the symbolic partition graph that are
/// safe for in-place host aliasing.
pub(super) fn discover_host_alias_pairs(graph: &Graph) -> Vec<(usize, usize, ValueId)> {
    let mut pairs = Vec::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, indices, updates) = if is_tensor_scatter {
            let [Some(data), Some(updates), Some(write_indices)] = prod.inputs() else {
                continue;
            };
            (data, write_indices, updates)
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (data, indices, updates)
        };
        let Some(in_slot) = graph.inputs().iter().position(|&id| id == *data) else {
            continue;
        };
        if graph.outputs().contains(data) || graph.uses(*data).as_slice() != [(prod_id, 0)] {
            continue;
        }
        let dtype = graph.value(*data).dtype();
        let align = match dtype {
            DataType::Float32 => 4usize,
            DataType::Float16 => 8,
            DataType::BFloat16 if is_tensor_scatter => 8,
            DataType::Float8E4M3FN => 16,
            _ => continue,
        };
        if graph.value(out_id).dtype() != dtype || graph.value(*updates).dtype() != dtype {
            continue;
        }
        let Some(shape) = graph.value(*data).tensor_shape() else {
            continue;
        };
        let axis_ok = if is_tensor_scatter {
            shape.len() == 4
                && matches!(
                    crate::scatter::tensor_scatter_axis_mode(prod, 4),
                    Some((2, _))
                )
        } else {
            shape.len() == 4 && crate::scatter::elements_axis(prod, 4) == Some(2)
        };
        if !axis_ok {
            continue;
        }
        if !shape[3]
            .as_static()
            .is_some_and(|w| w > 0 && w.is_multiple_of(align))
        {
            continue;
        }
        // Packed caches already have a flat storage descriptor. FP32 needs
        // a proven flat reader before the runtime can lend us the same buffer.
        if dtype == DataType::Float32
            && (shape[0].as_static() != Some(1) || !flat_attention_cache(graph, out_id))
        {
            continue;
        }
        // Trace `indices` back through shape/slice view ops to its root graph input.
        let mut cur = *indices;
        for _ in 0..6 {
            if graph.inputs().contains(&cur) {
                break;
            }
            let Some(pid) = graph.value(cur).producer() else {
                break;
            };
            let pn = graph.node(pid);
            let view_ok = if is_tensor_scatter {
                matches!(
                    pn.op_type.as_str(),
                    "Expand" | "Unsqueeze" | "Squeeze" | "Reshape" | "Slice" | "Gather"
                )
            } else {
                matches!(pn.op_type.as_str(), "Expand" | "Unsqueeze" | "Reshape")
            };
            if pn.is_default_domain()
                && view_ok
                && let Some(Some(src)) = pn.inputs().first()
            {
                cur = *src;
            } else {
                break;
            }
        }
        if graph.inputs().contains(&cur) {
            pairs.push((in_slot, out_slot, cur));
        }
    }
    pairs
}

pub(crate) struct SymbolicGraph {
    pub(super) constants: Vec<bool>,
    pub(super) mapped_slots: Vec<usize>,
    pub(super) host_alias_pairs: Vec<(usize, usize, ValueId)>,
    pub(super) api: Api,
    pub(super) graph: Graph,
    pub(super) chunk_limit: usize,
    pub(super) row_compiler: Option<RowIndexCompiler>,
    pub(super) specializations: Mutex<Specializations>,
}

impl SymbolicGraph {
    pub(crate) fn supports_host_alias(
        &self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> bool {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64"))
            || axis != 2
            || rows == 0
            || self.api.borrow_host_buffer.is_none()
        {
            return false;
        }
        self.host_alias_pairs
            .iter()
            .any(|&(in_slot, out_slot, slot_id)| {
                self.graph
                    .value(self.graph.inputs()[in_slot])
                    .name
                    .as_deref()
                    == Some(input)
                    && self
                        .graph
                        .value(self.graph.outputs()[out_slot])
                        .name
                        .as_deref()
                        == Some(output)
                    && self.graph.value(slot_id).name.as_deref() == Some(slot)
            })
    }
}

// Keep short decode geometries warm across requests. Never retain one
// executable for every KV length encountered during a long decode.
pub(super) const MAX_CACHED_DECODE_SHAPES: usize = 4;
pub(super) const MAX_CACHED_PREFILL_SHAPES: usize = 16;
// Per symbolic graph, bound inactive prefill and alternate append profiles
// by estimated private packed constants and retained output deltas.
// Scratch and driver allocations are opaque, so this is not an RSS limit.
pub(super) const MAX_INACTIVE_PROFILE_BYTES: usize = 2 << 30;

mod specialization;
pub(super) use specialization::*;

mod preparation;
pub(super) use preparation::*;

fn reuse_staging(
    previous: &mut [Option<Buffer<'static>>],
    next: &mut [Option<Buffer<'static>>],
    ports: &[Tensor],
) {
    for ((previous, next), port) in previous.iter_mut().zip(next).zip(ports) {
        if next.is_none()
            && previous
                .as_ref()
                .is_some_and(|buffer| buffer.bytes == port.bytes)
        {
            *next = previous.take();
        }
    }
}

pub(super) struct StatePair {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) exec_output: usize,
    kind: StateKind,
}

#[derive(Clone, Copy)]
enum StateKind {
    Attention,
    Convolution,
    Recurrent,
}

pub(super) struct GraphKernel {
    pub(super) repack_bytes: usize,
    pub(super) constants: Vec<bool>,
    pub(super) input_shapes: Vec<(DataType, Vec<usize>)>,
    pub(super) input_bytes: Vec<usize>,
    pub(super) staged_inputs: Vec<bool>,
    pub(super) output_shapes: Vec<(DataType, Vec<usize>)>,
    pub(super) output_bytes: Vec<usize>,
    pub(super) active_outputs: Vec<usize>,
    pub(super) mapped_slots: Vec<usize>,
    pub(super) is_mapped_slot: Vec<bool>,
    pub(super) is_compact_bank: Vec<bool>,
    pub(super) bindings: Vec<InputBinding>,
    pub(super) weight_inputs: Vec<bool>,
    pub(super) state_pairs: Vec<StatePair>,
    pub(super) index_status: GraphIndexStatus,
    length_limits: Vec<(usize, usize)>,
    pub(super) execution: Mutex<GraphExecution>,
}

pub(super) struct GraphExecution {
    // Owned by the same device and protected by the specialization lock.
    pub(super) history: HashMap<usize, Buffer<'static>>,
    pub(super) resident: Vec<bool>,
    pub(super) device: Device,
    pub(super) executable: Executable,
    pub(super) inputs: Vec<Option<Buffer<'static>>>,
    pub(super) outputs: Vec<Option<Buffer<'static>>>,
    pub(super) row_bindings: Vec<RowBinding>,
    pub(super) recurrent: HashMap<usize, Buffer<'static>>,
    pub(super) mappings: Vec<(u64, RetainedMapping)>,
}

pub(super) struct RetainedMapping {
    // The imported handle must be dropped before its host lease.
    pub(super) buffer: Buffer<'static>,
    pub(super) source: nxrt_ep_api::abi::resources::RetainedMappedSource,
}

// Host row bindings must satisfy Send independently of the device handles.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<RowBinding>();
};

// SAFETY: prepare checks the backend's thread-transfer capability. These handles
// and their Device references are confined to one owner under the execution mutex.
unsafe impl Send for GraphExecution {}

#[cfg(all(test, target_os = "macos"))]
pub(in crate::drift) fn import_input<'a>(
    device: &Device,
    backing: &'a [u8],
    data: *const u8,
    bytes: usize,
) -> Result<(Buffer<'a>, std::ops::Range<usize>)> {
    let range = imported_range(backing, data, bytes)?;
    Ok((device.import(backing)?, range))
}

pub(super) fn imported_range(
    backing: &[u8],
    data: *const u8,
    bytes: usize,
) -> Result<std::ops::Range<usize>> {
    (data as usize)
        .checked_sub(backing.as_ptr() as usize)
        .and_then(|offset| offset.checked_add(bytes).map(|end| offset..end))
        .filter(|range| range.end <= backing.len())
        .ok_or_else(|| invalid("whole-graph mapped input exceeds its certified backing"))
}

// Lowering can reorder or split input ports. Prefer the common unchanged
// order, but require the exact source slot and byte interval in either case.
fn matching_port(previous: &[InputBinding], port: usize, binding: &InputBinding) -> Option<usize> {
    if previous.get(port) == Some(binding) {
        Some(port)
    } else {
        previous.iter().position(|b| b == binding)
    }
}

#[test]
fn immutable_port_reuse_requires_exact_source_and_byte_interval() {
    let previous = [(2, 0..64), (2, 64..128), (3, 0..64)];
    assert_eq!(matching_port(&previous, 1, &(2, 64..128)), Some(1));
    assert_eq!(matching_port(&previous, 2, &(2, 0..64)), Some(0));
    assert_eq!(matching_port(&previous, 1, &(2, 32..96)), None);
    assert_eq!(matching_port(&previous, 0, &(4, 0..64)), None);
    assert_eq!(matching_port(&previous, 4, &(3, 0..32)), None);
}

// Channel slices in a BHWC buffer preserve the dense host order for a
// single vector or a single spatial position with no channel padding.
pub(super) fn direct_weight_layout([batch, height, width, channels]: [i32; 4]) -> bool {
    batch == 1 && (channels == 4 || (height == 1 && width == 1 && channels % 4 == 0))
}

impl GraphKernel {
    // Only the active profile may own staging or imported mappings. An
    // append bucket keeps its bounded scratch, validated against the supplied
    // past (including clearing the masked tail) on every invocation.
    fn release_staging(&mut self) -> Result<()> {
        let exec = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        exec.inputs.iter_mut().for_each(|slot| *slot = None);
        exec.outputs.iter_mut().for_each(|slot| *slot = None);
        exec.resident.fill(false);
        exec.recurrent.clear();
        exec.mappings.clear();
        Ok(())
    }

    pub(super) fn set_profile_constants(&mut self, constants: &[bool]) -> Result<()> {
        self.set_constant_inputs(constants);
        let exec = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        // A private matrix port can preserve dense row order even when the
        // ordinary BHWC port would reorder the channels. Keep the certified
        // mapping eligible only if every port for that slot can consume it.
        // The backend can still decline direct binding, so reserve the full
        // fallback repack cost against the inactive profile budget.
        // Half tensors already use flat word ports. Keep their existing import
        // eligibility, including the padding exclusion set at compilation.
        for ((slot, _), port) in self.bindings.iter().zip(&exec.executable.inputs) {
            if self.constants[*slot] && !direct_weight_layout(port.shape()) {
                if self.input_shapes[*slot].0 == DataType::Float32 && !port.matrix_import_candidate
                {
                    self.is_mapped_slot[*slot] = false;
                }
                let channels = port.shape()[3] as usize;
                let packed = (port.bytes / channels).saturating_mul(channels.next_multiple_of(4));
                self.repack_bytes = self.repack_bytes.saturating_add(packed);
            }
        }
        Ok(())
    }

    /// Called only between specializations of the same symbolic graph under
    /// its lock. A byte count alone does not identify immutable contents.
    fn take_resident_constants(&mut self, prior: &mut Self) -> Result<()> {
        let old = prior
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        let next = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        if !std::rc::Rc::ptr_eq(&old.device.0, &next.device.0) {
            return Ok(());
        }
        // Keep the imported handle and source lease together across prefill,
        // append and resize. Execution revalidates the identity, address and
        // range of each live input and releases mappings that are no longer used.
        next.mappings = std::mem::take(&mut old.mappings);
        for (j, binding @ (slot, _)) in self.bindings.iter().enumerate() {
            if !self.constants[*slot]
                || prior.constants.get(*slot) != Some(&true)
                || prior.input_shapes.get(*slot) != Some(&self.input_shapes[*slot])
            {
                continue;
            }
            if let Some(i) = matching_port(&prior.bindings, j, binding)
                && old.resident[i]
                && old.inputs[i]
                    .as_ref()
                    .is_some_and(|v| v.bytes == next.executable.inputs[j].bytes)
            {
                // A flat decode port can also accept the resident buffer.
                // Importing here would discard it and force another upload
                // when the next prefill needs the non-flat layout again.
                self.is_mapped_slot[*slot] = false;
                next.inputs[j] = old.inputs[i].take();
                next.resident[j] = true;
                old.resident[i] = false;
            }
        }
        Ok(())
    }
}

// Private folding can resolve every extent even when the Host graph still
// declares symbolic outputs. Use the same logical ports as a cached profile.
fn profile_outputs(
    inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    expected: &[(DataType, Vec<usize>)],
    outputs: &[(DataType, Vec<usize>)],
) -> Option<Vec<Vec<usize>>> {
    (inputs.len() == expected.len()
        && inputs.iter().zip(expected).all(|(actual, (dtype, shape))| {
            actual.present && actual.dtype == *dtype && actual.shape == shape.as_slice()
        }))
    .then(|| outputs.iter().map(|(_, shape)| shape.clone()).collect())
}

#[cfg(test)]
#[test]
fn fixed_profile_metadata_requires_exact_inputs_and_keeps_logical_output_order() {
    use nxrt_ep_api::TensorMetadata;
    let f = DataType::Float32;
    let h = DataType::Float16;
    let expected = [(f, vec![1, 3]), (h, vec![3, 5])];
    let outputs = [(h, vec![1, 5]), (f, vec![])];
    let a = TensorMetadata::new(f, &[1, 3], true);
    let b = TensorMetadata::new(h, &[3, 5], true);
    assert_eq!(
        profile_outputs(&[a, b], &expected, &outputs),
        Some(vec![vec![1, 5], vec![]])
    );
    assert!(profile_outputs(&[a], &expected, &outputs).is_none());
    for wrong in [
        TensorMetadata::new(f, &[3, 5], true),
        TensorMetadata::new(h, &[5, 3], true),
        TensorMetadata::new(h, &[3, 5], false),
    ] {
        assert!(profile_outputs(&[a, wrong], &expected, &outputs).is_none());
    }
}

impl Kernel for GraphKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        profile_outputs(inputs, &self.input_shapes, &self.output_shapes).map(Some).ok_or_else(|| invalid(format!(
            "compiled Drift partition expects {:?}, got {inputs:?}; bind the compiled input shapes and dtypes",
            self.input_shapes
        )))
    }

    fn set_constant_inputs(&mut self, constants: &[bool]) {
        // Only the host's immutable-input contract authorizes reuse. Initializer
        // metadata alone includes overridable graph inputs.
        for (slot, flag) in self.constants.iter_mut().enumerate() {
            *flag = constants.get(slot) == Some(&true)
                && matches!(
                    self.input_shapes[slot].0,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Uint32
                )
                && !self.is_compact_bank[slot];
        }
    }

    fn uses_workspace(&self) -> bool {
        false
    }

    fn mapped_input_slots(&self) -> &[usize] {
        &self.mapped_slots
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        if inputs.len() != self.input_shapes.len() || outputs.len() != self.output_shapes.len() {
            return Err(invalid(
                "whole graph boundary arity differs from the compiled model",
            ));
        }
        for (slot, ((input, (dtype, shape)), &bytes)) in inputs
            .iter()
            .zip(&self.input_shapes)
            .zip(&self.input_bytes)
            .enumerate()
        {
            if input.dtype != *dtype
                || input.shape != shape
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph input {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if input.byte_offset != 0
                || (bytes > 0
                    && (input.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (input.data.0 as usize).checked_add(bytes).is_none()))
            {
                input.validate()?;
            }
        }
        for &(slot, limit) in &self.length_limits {
            let bytes = nxrt_ep_api::tensor::host::dense_bytes(&inputs[slot])?;
            for (index, word) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let length = i64::from_ne_bytes(*word);
                if !matches!(usize::try_from(length),Ok(n) if n<=limit) {
                    return Err(invalid(format!(
                        "ML Drift Attention nonpad_kv_seqlen[{index}]={length} must be in 0..={limit}"
                    )));
                }
            }
        }
        for (slot, ((output, (dtype, shape)), &bytes)) in outputs
            .iter()
            .zip(&self.output_shapes)
            .zip(&self.output_bytes)
            .enumerate()
        {
            if output.dtype != *dtype
                || output.shape != shape
                || output.is_absent()
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph output {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if output.byte_offset != 0
                || (bytes > 0
                    && (output.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (output.data.0 as usize).checked_add(bytes).is_none()))
            {
                output.validate()?;
            }
        }
        let mut execution = self
            .execution
            .lock()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        let GraphExecution {
            device,
            executable,
            resident: constant_resident,
            inputs: bound_inputs,
            outputs: bound_outputs,
            row_bindings,
            recurrent,
            mappings,
            ..
        } = &mut *execution;
        let input_started = graph_timer();
        let mut reusable_states = HashMap::new();
        let mut reused_state_bytes = 0;
        let mut reused_kv_bytes = 0;
        let mut reused_convolution_bytes = 0;
        if !recurrent.is_empty() {
            for pair in &self.state_pairs {
                let input = &inputs[pair.input];
                let bytes = input.byte_size();
                let Some(resident) = recurrent
                    .get_mut(&pair.output)
                    .filter(|buffer| buffer.bytes == bytes && bytes != 0)
                else {
                    continue;
                };
                // SAFETY: the dispatcher validated this dense host input. Comparing
                // the contents allows callers to reset or substitute state freely.
                let supplied = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), bytes) };
                if resident.host_bytes()? == supplied {
                    reusable_states.insert(pair.input, pair.output);
                    reused_state_bytes += bytes;
                    match pair.kind {
                        StateKind::Attention => reused_kv_bytes += bytes,
                        StateKind::Convolution => reused_convolution_bytes += bytes,
                        StateKind::Recurrent => {}
                    }
                }
            }
        }
        let mut input_allocations = 0;
        let mut staged_input_bytes = 0;
        let mut staged_weight_bytes = 0;
        // Weight views share the retained backing across executions and graph
        // specializations. Each port still binds exactly its declared subrange.
        let mut compact_inputs = HashMap::new();
        if !row_bindings.is_empty() {
            for plan in row_bindings.iter_mut() {
                let [rows, identities] = plan.prepare(inputs, context)?;
                compact_inputs.insert(plan.first_port, rows);
                compact_inputs.insert(plan.first_port + 1, identities);
            }
        }
        let mut mapping_used = vec![false; mappings.len()];
        let mut last_mapping_idx = 0usize;
        let mut imported = Vec::with_capacity(inputs.len());
        for (slot, input) in inputs.iter().enumerate() {
            let entry = if self.is_mapped_slot[slot] && !self.is_compact_bank[slot] {
                if let Some(backing) = input.mapped_source() {
                    let range = imported_range(backing, input.data_ptr(), input.byte_size())?;
                    let key = input.mapped_source_identity().ok_or_else(|| {
                        invalid("whole graph mapped input has no certified source identity")
                    })?;
                    let idx = if let Some((cached_key, cached)) = mappings.get(last_mapping_idx)
                        && *cached_key == key
                    {
                        let retained = cached.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx
                    } else if let Some(idx) = mappings.iter().position(|(k, _)| *k == key) {
                        let retained = mappings[idx].1.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx = idx;
                        idx
                    } else {
                        let source = input.retain_mapped_source()?.ok_or_else(|| {
                            invalid("whole graph cannot retain the certified input mapping")
                        })?;
                        let bytes = source.bytes();
                        // SAFETY: the handle and source move together into
                        // RetainedMapping, whose handle is dropped first.
                        let bytes =
                            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
                        // SAFETY: the retained host source certifies the
                        // readable import extent and owns it until drop.
                        let buffer =
                            unsafe { device.import_backing(bytes, source.import_backing_len())? };
                        let idx = mappings.len();
                        mappings.push((key, RetainedMapping { buffer, source }));
                        mapping_used.push(true);
                        last_mapping_idx = idx;
                        idx
                    };
                    mapping_used[idx] = true;
                    Some((idx, range))
                } else {
                    None
                }
            } else {
                None
            };
            imported.push(entry);
        }
        if mapping_used.iter().any(|&used| !used) {
            let mut remap = vec![0usize; mappings.len()];
            let mut write = 0usize;
            for (read, &used) in mapping_used.iter().enumerate() {
                if used {
                    remap[read] = write;
                    write += 1;
                }
            }
            let mut iter = mapping_used.iter();
            mappings.retain(|_| *iter.next().unwrap_or(&false));
            for slot in imported.iter_mut().flatten() {
                slot.0 = remap[slot.0];
            }
        }
        // Revalidate the physical window on every binding. A cached profile
        // can also run with a different mapping or an ordinary host slice.
        for ((slot, part), port) in self.bindings.iter().zip(&executable.inputs) {
            if let Some((idx, whole)) = &mut imported[*slot] {
                if port.half_prefix {
                    if let Some(window) =
                        filter_window(whole, mappings[*idx].1.source.bytes().len())
                    {
                        *whole = window;
                    } else {
                        imported[*slot] = None;
                    }
                } else if !(whole.start + part.start).is_multiple_of(port.element_bytes()) {
                    imported[*slot] = None;
                }
            }
        }
        let can_borrow_host = device.can_borrow_host();
        let has_reusable_states = !reusable_states.is_empty();
        let borrowed = inputs
            .iter()
            .zip(&imported)
            .enumerate()
            .map(|(slot, (input, imported))| {
                if !can_borrow_host
                    || self.constants[slot]
                    || imported.is_some()
                    || input.byte_size() == 0
                    || self.staged_inputs[slot]
                    || self.is_compact_bank[slot]
                    || self
                        .bindings
                        .binary_search_by_key(&slot, |(s, _)| *s)
                        .is_err()
                    || (has_reusable_states && reusable_states.contains_key(&slot))
                {
                    return Ok(None);
                }
                // SAFETY: validation established a live, dense host input.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                device.borrow_input(bytes).map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        for (port, ((slot, range), staging)) in self
            .bindings
            .iter()
            .zip(bound_inputs.iter_mut())
            .enumerate()
        {
            if imported[*slot].is_some()
                || borrowed[*slot].is_some()
                || (has_reusable_states && reusable_states.contains_key(slot))
            {
                // This port already has live backing. Retaining a copy from a
                // staged call can keep an entire KV input allocation resident.
                *staging = None;
                constant_resident[port] = false;
                continue;
            }
            if constant_resident[port] && staging.is_some() {
                continue;
            }
            let prefix = usize::from(executable.inputs[port].half_prefix) * 2;
            let size = range.len();
            staged_input_bytes += size;
            if self.weight_inputs[*slot] {
                staged_weight_bytes += size;
            }
            if staging.is_none() {
                *staging = Some(device.allocate(size, true)?);
                input_allocations += 1;
            }
            let buffer = staging.as_mut().expect("staging buffer was allocated");
            let bytes = if let Some(prepared) = compact_inputs.get(&port) {
                prepared
            } else {
                let end = range.end.min(self.input_bytes[*slot]);
                // SAFETY: compilation validated the host range. Its only
                // wire expansions are half padding and BOOL widening.
                unsafe {
                    std::slice::from_raw_parts(
                        inputs[*slot].data_ptr::<u8>().add(range.start),
                        end - range.start,
                    )
                }
            };
            if self.input_shapes[*slot].0 == DataType::Bool && self.staged_inputs[*slot] {
                // Widen into the reusable device allocation directly. A
                // byte-addressed feed cannot be borrowed as an I32 port.
                for (dst, &v) in buffer.host_bytes()?.chunks_exact_mut(4).zip(bytes) {
                    dst.copy_from_slice(&bool_word(v));
                }
                constant_resident[port] = self.constants[*slot];
                continue;
            }
            let (start, rest) = buffer.host_bytes()?.split_at_mut(prefix);
            start.fill(0);
            let (data, padding) = rest.split_at_mut(bytes.len());
            if self.constants[*slot] && self.weight_inputs[*slot] {
                transfer::stage_weight(data, bytes);
            } else {
                data.copy_from_slice(bytes);
            }
            padding.fill(0);
            constant_resident[port] = self.constants[*slot] && !compact_inputs.contains_key(&port);
        }
        let input_spans = self
            .bindings
            .iter()
            .zip(bound_inputs.iter())
            .map(|((slot, part), staging)| match &imported[*slot] {
                Some((idx, whole)) => mappings[*idx]
                    .1
                    .buffer
                    .span(whole.start + part.start..whole.start + part.end),
                None => {
                    if has_reusable_states && let Some(output) = reusable_states.get(slot) {
                        recurrent[output].span(part.clone())
                    } else if let Some(buffer) = &borrowed[*slot] {
                        buffer.span(part.clone())
                    } else {
                        staging
                            .as_ref()
                            .expect("staging buffer was allocated")
                            .span(0..part.len())
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let active_count = self.active_outputs.len();
        if active_count == 0 {
            return Ok(());
        }
        // Ordinary outputs of checked graphs publish only after the device
        // status is valid. Explicit owner scratch is discardable on failure.
        let mut direct = if device.can_borrow_host() {
            if !self.index_status.checked && self.state_pairs.is_empty() {
                vec![true; active_count]
            } else {
                let all_scratch = crate::shared_tensor::scratch_outputs(outputs);
                self.active_outputs
                    .iter()
                    .map(|&outer| all_scratch[outer])
                    .collect()
            }
        } else {
            vec![false; active_count]
        };
        for ((direct, &outer), port) in direct
            .iter_mut()
            .zip(&self.active_outputs)
            .zip(&executable.outputs)
        {
            *direct &= self.output_bytes[outer] == port.bytes;
        }
        let mut active_exec_slot = vec![None; outputs.len()];
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            active_exec_slot[outer_slot] = Some(exec_slot);
        }
        let mut output_allocations = 0;
        for (slot, (staging, port)) in bound_outputs
            .iter_mut()
            .zip(&executable.outputs)
            .enumerate()
        {
            if direct.get(slot).copied().unwrap_or(false) {
                // The caller's shared scratch is the output allocation. A
                // previous staged call may have left a full state buffer here.
                *staging = None;
            } else if staging.is_none() {
                *staging = Some(device.allocate(port.bytes, true)?);
                output_allocations += 1;
            }
        }
        let run_started;
        {
            let mut borrowed: Vec<Option<Buffer<'_>>> = (0..active_count).map(|_| None).collect();
            for (outer_slot, output) in outputs.iter_mut().enumerate() {
                if let Some(exec_slot) = active_exec_slot[outer_slot]
                    && direct[exec_slot]
                {
                    // SAFETY: all outputs were validated as writable dense host
                    // tensors. The buffer cannot outlive this dispatch.
                    borrowed[exec_slot] = Some(unsafe { device.borrow_output(output) }?);
                }
            }
            let output_spans = bound_outputs
                .iter()
                .zip(&executable.outputs)
                .enumerate()
                .map(|(slot, (staging, port))| {
                    if let Some(buffer) = borrowed.get(slot).and_then(Option::as_ref) {
                        buffer.span(0..port.bytes)
                    } else {
                        staging
                            .as_ref()
                            .expect("output staging was allocated")
                            .span(0..port.bytes)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            run_started = graph_timer();
            device.execute(&[Dispatch {
                executable,
                inputs: &input_spans,
                outputs: &output_spans,
            }])?;
        }
        if self.index_status.checked {
            let status = bound_outputs[active_count]
                .as_mut()
                .expect("status staging was allocated")
                .host_bytes()?;
            self.index_status.validate(status, inputs)?;
        }
        let output_started = graph_timer();
        let mut copied_output_bytes = 0;
        let mut direct_output_bytes = 0;
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            let output = &mut outputs[outer_slot];
            if direct[exec_slot] {
                direct_output_bytes += output.byte_size();
                continue;
            }
            copied_output_bytes += output.byte_size();
            let src = &bound_outputs[exec_slot]
                .as_mut()
                .expect("output staging was allocated")
                .host_bytes()?[..self.output_bytes[outer_slot]];
            // SAFETY: the validated host destination is disjoint from staging
            // and covers exactly these logical bytes, excluding wire padding.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), output.data_ptr_mut::<u8>(), src.len());
            }
        }
        // Rotate only a successful staged state. A caller with explicit scratch
        // owns its own committed/scratch lifetime and never needs this copy.
        recurrent.retain(|outer_output, _| {
            self.state_pairs
                .iter()
                .find(|pair| pair.output == *outer_output)
                .is_some_and(|pair| !direct[pair.exec_output])
        });
        for pair in &self.state_pairs {
            if direct[pair.exec_output] {
                continue;
            }
            let produced = bound_outputs[pair.exec_output]
                .take()
                .expect("state staging was allocated");
            let previous = recurrent.insert(pair.output, produced);
            bound_outputs[pair.exec_output] = previous
                .filter(|buffer| buffer.bytes == executable.outputs[pair.exec_output].bytes);
        }
        if let Some(((input_started, run_started), output_started)) =
            input_started.zip(run_started).zip(output_started)
        {
            eprintln!(
                "drift-graph-run inputs={} outputs={} host_upload_bytes={} host_weight_upload_bytes={} host_download_bytes={} direct_output_bytes={} reused_state_bytes={} reused_kv_bytes={} reused_convolution_bytes={} imported_mappings={} staging_allocations={}/{} bind_ms={:.3} run_ms={:.3} publish_ms={:.3}",
                self.bindings.len(),
                outputs.len(),
                staged_input_bytes,
                staged_weight_bytes,
                copied_output_bytes,
                direct_output_bytes,
                reused_state_bytes,
                reused_kv_bytes,
                reused_convolution_bytes,
                mappings.len(),
                input_allocations,
                output_allocations,
                (run_started - input_started).as_secs_f64() * 1000.0,
                (output_started - run_started).as_secs_f64() * 1000.0,
                output_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }
}
