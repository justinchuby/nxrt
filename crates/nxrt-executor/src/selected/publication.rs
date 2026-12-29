//! Publication is independent of the number of regions that produced the
//! values. Build directly into the requested representation. The owning
//! collection escapes only after execution, validation and cleanup succeed.
use super::*;

/// Index the finalized graph once. Every occurrence of one source value
/// refers to its first result, including when that slot belongs to the caller.
pub struct OutputPositions {
    first: FastMap<ValueId, usize>,
    has_repeats: bool,
    has_consumed_constant: bool,
    has_producerless: bool,
    first_container: Option<ValueId>,
}

impl OutputPositions {
    pub fn new(graph: &Graph, is_container: impl Fn(ValueId) -> bool) -> Self {
        let mut first =
            FastMap::with_capacity_and_hasher(graph.outputs().len(), Default::default());
        let mut first_container = None;
        let mut has_consumed_constant = false;
        let mut has_producerless = false;
        for (position, &value) in graph.outputs().iter().enumerate() {
            first.entry(value).or_insert(position);
            has_producerless |= graph.value(value).producer().is_none();
            has_consumed_constant |=
                graph.is_constant_initializer(value) && !graph.value(value).consumers().is_empty();
            if first_container.is_none() && is_container(value) {
                first_container = Some(value);
            }
        }
        Self {
            first_container,
            has_repeats: first.len() != graph.outputs().len(),
            has_consumed_constant,
            has_producerless,
            first,
        }
    }

    pub(super) fn incompatible_container(
        &self,
        outputs: &RegionOutputs<'_>,
    ) -> Option<(ValueId, &'static str)> {
        self.first_container.zip(outputs.tensor_operation())
    }

    pub(super) fn fully_bound(
        &self,
        outputs: &RegionOutputs<'_>,
        external: &ExternalBindings<'_>,
    ) -> bool {
        // An owned result may have external storage for an interior value
        // (e.g. a control-flow branch). Only bound destinations resolve each
        // port against graph outputs. Repeated positions share one writer.
        if !matches!(outputs.0, Destination::Bound(_) | Destination::AllBound) {
            return false;
        }
        debug_assert!(external.outputs.keys().all(|id| self.contains(id)));
        external.outputs.len() == self.first.len()
    }

    pub(super) fn contains(&self, value: &ValueId) -> bool {
        self.first.contains_key(value)
    }

    /// Return the original position for a repeat. Unique-output graphs
    /// need no index lookups during publication.
    pub fn repeated_from(&self, position: usize, value: ValueId) -> Option<usize> {
        if !self.has_repeats {
            return None;
        }
        self.first
            .get(&value)
            .copied()
            .filter(|&first| first < position)
    }
}

pub struct RegionOutputs<'a>(Destination<'a>);

enum Destination<'a> {
    Tensors(&'a mut Vec<Tensor>, &'static str),
    Values(&'a mut Vec<SessionOutput>),
    Bound(&'a mut crate::DeviceBindingOutputs),
    AllBound,
}

impl RegionOutputs<'_> {
    pub fn tensors<E>(
        count: usize,
        operation: &'static str,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<Tensor>, E> {
        let mut outputs = Vec::with_capacity(count);
        execute(RegionOutputs(Destination::Tensors(&mut outputs, operation)))?;
        Ok(outputs)
    }

    pub fn values<E>(
        count: usize,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<SessionOutput>, E> {
        let mut outputs = Vec::with_capacity(count);
        execute(RegionOutputs(Destination::Values(&mut outputs)))?;
        Ok(outputs)
    }

    pub fn bound<E>(
        count: usize,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<crate::DeviceBindingOutputs, E> {
        let mut outputs = crate::DeviceBindingOutputs::with_capacity(count);
        execute(RegionOutputs(Destination::Bound(&mut outputs)))?;
        Ok(outputs)
    }

    /// Tensor-only consumers need an actionable error before any kernel runs.
    fn tensor_operation(&self) -> Option<&'static str> {
        match &self.0 {
            Destination::Values(_) => None,
            Destination::Tensors(_, operation) => Some(operation),
            Destination::Bound(_) => Some("run_with_device_bindings"),
            Destination::AllBound => Some("execution with all outputs bound"),
        }
    }

    pub(super) fn requires_bound_outputs(&self) -> bool {
        matches!(self.0, Destination::AllBound)
    }

    pub(super) fn all_bound() -> Self {
        Self(Destination::AllBound)
    }

    pub fn push_tensor(&mut self, tensor: Tensor) -> Result<()> {
        match &mut self.0 {
            Destination::Tensors(values, _) => values.push(tensor),
            Destination::Values(values) => values.push(SessionOutput::Tensor(tensor)),
            Destination::Bound(values) => values.push(Some(tensor)),
            Destination::AllBound => return Err(RuntimeError::Internal(
                "scoped region returned an owned tensor while all output ports were bound. Check the compiled output bindings".into(),
            )),
        }
        Ok(())
    }

    pub fn push_bound(&mut self) -> Result<()> {
        match &mut self.0 {
            Destination::Bound(values) => values.push(None),
            Destination::AllBound => {}
            _ => return Err(RuntimeError::Internal(
                "an unbound invocation suppressed a graph output. Check the output binding plan"
                    .into(),
            )),
        }
        Ok(())
    }

    pub(super) fn push_value(&mut self, value: SessionOutput) -> Result<()> {
        match &mut self.0 {
            Destination::Values(values) => values.push(value),
            _ => return Err(RuntimeError::SequenceOp {
                op: "<graph output>".into(),
                reason: "tensor execution cannot return a container graph output. Use InferenceSession::run_outputs with owned Tensor inputs to preserve it.".into(),
            }),
        }
        Ok(())
    }

    /// Byte-backed copies get fresh storage from the plan. Immutable string
    /// payloads can be shared by both direct and routed results.
    pub fn copy_host_tensor(
        allocator: &crate::HostTensorAllocator,
        tensor: &Tensor,
    ) -> Result<Tensor> {
        if tensor.dtype == DataType::String {
            Ok(tensor.try_clone()?)
        } else {
            Ok(allocator.copy_tensor(tensor)?)
        }
    }

    /// Only the first occurrence consumes the producer or requests a readback.
    /// Apply invocation-local accounting and release policy to each fresh copy.
    pub fn repeat(
        &mut self,
        first: usize,
        allocator: &crate::HostTensorAllocator,
        finish: impl FnOnce(Tensor) -> Tensor,
    ) -> Result<()> {
        let duplicate = |tensor: &Tensor| Self::copy_host_tensor(allocator, tensor).map(finish);
        let missing = || {
            RuntimeError::Internal(format!(
                "repeated output references unpublished slot {first}. Rebuild the graph output order"
            ))
        };
        let value = match &mut self.0 {
            Destination::Tensors(values, _) => {
                values.push(duplicate(values.get(first).ok_or_else(missing)?)?);
                return Ok(());
            }
            Destination::Bound(values) => {
                let previous = values.get(first).ok_or_else(missing)?;
                values.push(previous.as_ref().map(duplicate).transpose()?);
                return Ok(());
            }
            Destination::Values(values) => values.get(first).ok_or_else(missing)?,
            Destination::AllBound => return Ok(()),
        };
        let copy = match value {
            SessionOutput::Tensor(tensor) => SessionOutput::Tensor(duplicate(tensor)?),
            SessionOutput::Sequence(sequence) => SessionOutput::Sequence(sequence.clone()),
            SessionOutput::MapSequence(maps) => SessionOutput::MapSequence(maps.clone()),
            SessionOutput::Map(map) => SessionOutput::Map(map.clone()),
        };
        self.push_value(copy)
    }
}

impl Executor {
    pub(super) fn seed_bound_constants(
        &mut self,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
    ) -> Result<()> {
        // A consumer can read a bound output through its external address.
        // Seed consumed constants before any kernel can read the binding.
        if external.disjoint_host_outputs || self.output_positions.has_consumed_constant {
            for (&vid, output) in &external.outputs {
                if self.seeds_constant_early(vid, output, external) {
                    if !external.disjoint_host_outputs {
                        check_constant_destination(vid, output, external)?;
                    }
                    self.seed_producerless_output(vid, output, external, resolved)?;
                }
            }
        }
        Ok(())
    }

    fn seeds_constant_early(
        &self,
        vid: ValueId,
        output: &ExternalValue,
        external: &ExternalBindings<'_>,
    ) -> bool {
        self.graph.is_constant_initializer(vid)
            && (external.disjoint_host_outputs
                || (output.device.is_host_accessible()
                    && self.ep.device_id().is_host_accessible()
                    && !self.graph.value(vid).consumers().is_empty()))
    }

    fn seed_producerless_output(
        &mut self,
        vid: ValueId,
        output: &ExternalValue,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
    ) -> Result<()> {
        let scoped_host =
            external.disjoint_host_outputs || self.seeds_constant_early(vid, output, external);
        let external_input = external
            .inputs
            .get(&vid)
            .map(ExternalValue::readable_buffer)
            .transpose()?;
        let src = external_input
            .as_ref()
            .or_else(|| self.buffers.get(&vid))
            .or_else(|| {
                scoped_host
                    .then(|| self.shared_buffers.get(&vid).map(|owner| owner.buffer()))
                    .flatten()
            });
        let Some(src) = src else {
            if scoped_host {
                return Err(RuntimeError::Internal(format!(
                    "scoped Host output value#{} has no backing; retain its initializer or compile a producing node",
                    vid.0,
                )));
            }
            return Ok(());
        };
        let shape = resolved
            .get(&vid)
            .ok_or_else(|| RuntimeError::UnresolvedShape {
                value: format!("output value#{}", vid.0),
                op: "<bound output seed>".into(),
            })?;
        let dtype = self.value_dtypes[&vid];
        let size = nxrt_ir::checked_expected_bytes(dtype, shape).ok_or_else(|| {
            RuntimeError::shape_overflow(format!("output value#{}", vid.0), shape.clone())
        })?;
        if scoped_host && !output.accepts_output(dtype, shape, size.max(1)) {
            return Err(RuntimeError::Internal(format!(
                "scoped Host output value#{} source has {dtype:?} {shape:?} ({size} bytes), incompatible with bound {:?} {:?} ({} bytes); bind the exact compiled output geometry",
                vid.0, output.dtype, output.shape, output.len,
            )));
        }
        let mut dst = output.writable_buffer()?;
        if size > src.len() || size > dst.len() {
            return Err(RuntimeError::Internal(format!(
                "output value#{} needs {size} bytes, source has {} and destination {}; provide complete input and output backing",
                vid.0,
                src.len(),
                dst.len()
            )));
        }
        if external
            .inputs
            .get(&vid)
            .and_then(|value| value.strides.as_deref())
            .is_some_and(|strides| !nxrt_ir::is_contiguous(shape, strides))
        {
            let tensor = self.mark_private_tensor(self.value_tensor(vid, resolved, external)?);
            self.ep.copy_from_host(tensor.as_bytes(), &mut dst)?;
        } else {
            self.ep.copy(src, &mut dst, size)?;
        }
        Ok(())
    }

    pub(super) fn collect_run_outputs(
        &mut self,
        external: &ExternalBindings<'_>,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        nested: bool,
        decode_memo_eligible: bool,
        mut results: RegionOutputs<'_>,
    ) -> Result<ScopedRunResult> {
        // --- Collect graph outputs into owned tensors -----------------------
        // A view output (a layout op whose result aliases an input buffer) is
        // materialized to contiguous owned bytes here — external consumers and
        // the Python/DLPack boundary expect contiguous tensors.
        let _phase_collect = phase_span!(if nested {
            "run_scoped.collect_outputs.child"
        } else {
            "run_scoped.collect_outputs.top"
        });
        let mut host_output_bytes = 0usize;
        // Kernels wrote every distinct destination. Only producerless ports
        // can still need seeding. Keep accounting and shape memo publication.
        let count = if results.requires_bound_outputs() && !self.output_positions.has_producerless {
            0
        } else {
            self.graph.outputs().len()
        };
        for output_index in 0..count {
            let vid = self.graph.outputs()[output_index];
            if let Some(first) = self.output_positions.repeated_from(output_index, vid) {
                // The original slot may already own the producer's allocation
                // or a completed readback. Never consume the producer twice.
                results.repeat(first, &self.host_outputs, |copy| {
                    if copy.dtype != DataType::String {
                        host_output_bytes += copy.as_bytes().len();
                    }
                    self.mark_private_tensor(copy)
                })?;
                continue;
            }
            if self.value_dtypes.get(&vid) == Some(&DataType::String) {
                let tensor = self.string_values.remove(&vid).map(Ok).unwrap_or_else(|| {
                    self.string_initializers
                        .get(&vid)
                        .ok_or_else(|| self.missing_host_string(vid))?
                        .try_clone()
                        .map_err(RuntimeError::from)
                })?;
                results.push_tensor(self.mark_private_tensor(tensor))?;
                continue;
            }
            if let Some(ext) = external.outputs.get(&vid) {
                if self
                    .graph
                    .try_value(vid)
                    .is_some_and(|value| value.producer().is_none())
                    && !self.seeds_constant_early(vid, ext, external)
                {
                    self.seed_producerless_output(vid, ext, external, resolved)?;
                }
                results.push_bound()?;
                continue;
            }
            if self.map_values.contains(&vid) {
                let map = external.map_input(vid).cloned().ok_or_else(|| {
                    RuntimeError::Internal(format!(
                        "map graph output value#{} has no live runtime value",
                        vid.0
                    ))
                })?;
                results.push_value(SessionOutput::Map(map))?;
                continue;
            }
            if self.sequence_values.contains(&vid) {
                if let Some(maps) = self.map_sequences.remove(&vid) {
                    results.push_value(SessionOutput::MapSequence(maps))?;
                    continue;
                }
                let sequence = self.sequences.get(&vid).cloned().ok_or_else(|| {
                    RuntimeError::Internal(format!(
                        "sequence graph output value#{} has no live runtime value",
                        vid.0
                    ))
                })?;
                results.push_value(SessionOutput::Sequence(sequence))?;
                continue;
            }

            let dtype = self.value_dtypes[&vid];
            let shape = resolved[&vid].clone();
            // Top-level outputs: hand the produced host buffer to the caller
            // zero-copy when safe (the KV-cache round-trip the decode hot path
            // otherwise pays every step). Child (subgraph) outputs are copied
            // back into the parent scope, so keep them on the copy path.
            if !nested && let Some(tensor) = self.try_move_host_output(vid, &shape, dtype)? {
                results.push_tensor(self.mark_private_tensor(tensor))?;
                continue;
            }
            let root = self.root_of(vid);
            let (tensor, bytes) =
                if external.inputs.contains_key(&root) || external.outputs.contains_key(&root) {
                    let tensor = self.value_tensor(vid, resolved, external)?;
                    let bytes = tensor.as_bytes().len();
                    (tensor, bytes)
                } else {
                    self.contiguous_output_tensor(vid, &shape, dtype)?
                };
            host_output_bytes += bytes;
            results.push_tensor(self.mark_private_tensor(tensor))?;
        }
        // Attribution aid: at the top level, the number of graph-output bytes
        // materialized to host each run is the per-step cost of *not* keeping
        // outputs (e.g. a growing KV cache) in persistent device/host bindings.
        // Recorded as a counter (bytes as the "nanos" field) so the phase table
        // exposes total and per-call host-output traffic without extra logging.
        if !nested {
            phase_profile::record("collect_outputs.top_host_bytes", host_output_bytes as u128);
        }
        // F5 Stage 1: hand the just-used shape map (now including this step's
        // data-dependent JIT tail) back to the persistent working buffer so the
        // next replay step can take it in place — retaining every invariant
        // `Vec`'s allocation — rather than allocating a fresh map/`Vec`s per
        // token. Only on the memo-eligible eager path; otherwise the buffer
        // stays untouched (and empty).
        if decode_memo_eligible {
            self.decode_memo_resolved = std::mem::take(resolved);
        }
        Ok(ScopedRunResult::Executed)
    }
}

fn check_constant_destination(
    vid: ValueId,
    output: &ExternalValue,
    external: &ExternalBindings<'_>,
) -> Result<()> {
    let overlaps = |other: &ExternalValue| {
        output.ptr < other.ptr.saturating_add(other.len)
            && other.ptr < output.ptr.saturating_add(output.len)
    };
    if external.inputs.values().any(overlaps)
        || external
            .outputs
            .iter()
            .any(|(&id, other)| id != vid && overlaps(other))
    {
        return Err(EpError::InvalidTensorView {
            reason: format!("constant Host output value#{} overlaps another bound port. Bind independent storage before dispatch", vid.0),
        }.into());
    }
    Ok(())
}

#[test]
fn early_constant_write_requires_disjoint_bound_ports() {
    let storage = [0_i64; 4];
    let port = |offset| ExternalValue {
        backing_source: None,
        dtype: DataType::Int64,
        shape: vec![2],
        accepts_subshape: false,
        strides: None,
        fixed_stride_shape: None,
        ptr: storage.as_ptr() as usize + offset,
        len: 16,
        alignment: 8,
        device: nxrt_ir::DeviceId::cpu(),
    };
    let mut bindings = ExternalBindings::default();
    let value = ValueId(1);
    bindings.outputs.insert(value, port(0));
    bindings.inputs.insert(ValueId(2), port(16));
    check_constant_destination(value, &bindings.outputs[&value], &bindings).unwrap();
    bindings.inputs.insert(ValueId(2), port(8));
    assert!(check_constant_destination(value, &bindings.outputs[&value], &bindings).is_err());
    bindings.inputs.clear();
    bindings.outputs.insert(ValueId(3), port(0));
    assert!(check_constant_destination(value, &bindings.outputs[&value], &bindings).is_err());
}
