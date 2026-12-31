//! Scoped foreign/parent buffers share the external binding path, but may
//! never enter persistent pointer signatures or survive the synchronous call.
use super::*;

fn scoped_device_binding_error() -> RuntimeError {
    RuntimeError::UnsupportedModel { reason:"scoped Host inputs with device bindings require one host-accessible provider; use an explicit Host executor or the owned device-input API".into() }
}

/// A resolved, exclusive Host edge in this executable's private graph.
pub struct HostWriter<'a> {
    executor: &'a Executor,
    node: &'a nxrt_ir::Node,
    output: ValueId,
}

impl<'a> HostWriter<'a> {
    pub fn node(&self) -> &'a nxrt_ir::Node {
        self.node
    }
}

impl Executor {
    /// Resolve a direct, exclusive state edge on the executable graph. The
    /// position port can have other readers but must reach the writer directly.
    pub fn host_writer(&self, input: &str, output: &str, slot: &str) -> Option<HostWriter<'_>> {
        if !self.device_id().is_host_accessible() {
            return None;
        }
        let graph = self.graph();
        let external = |name: &str| {
            self.input_ports
                .index
                .get(name)
                .copied()
                .filter(|&id| !graph.is_initializer(id))
        };
        let past = external(input)?;
        let index = external(slot)?;
        let out = *self.output_index.get(output)?;
        let node = graph.node(graph.value(out).producer()?);
        (graph.num_uses(past) == 1
            && node.inputs().contains(&Some(past))
            && node.inputs().contains(&Some(index))
            && !graph.outputs().contains(&past)
            && !graph
                .captured_inputs_by_node()
                .values()
                .any(|ids| ids.contains(&past))
            && nxrt_ep_api::abi::is_plugin_fused_node(node))
        .then_some(HostWriter {
            executor: self,
            node,
            output: out,
        })
    }
}

/// Only the issuing executor may apply a compact output to its local port.
pub struct KvTail {
    owner: ExecutorInstanceId,
    output: ValueId,
    dtype: DataType,
    full: [usize; 4],
    rows: usize,
}

impl KvTail {
    pub(super) fn validate(
        &self,
        executor: &Executor,
        name: &str,
        binding: &DeviceIoBinding,
    ) -> Result<()> {
        let mut shape = self.full;
        shape[2] = self.rows;
        if executor.instance_id() != self.owner
            || executor.output_index.get(name) != Some(&self.output)
            || binding.binds_input()
            || binding.dtype != self.dtype
            || binding.physical_shape() != shape
            || binding.logical_shape() != shape
        {
            return Err(RuntimeError::Internal(format!(
                "compact KV binding '{name}' must belong to the certified writer and match its output-only {:?} {shape:?} destination. Rebuild the region bindings",
                self.dtype
            )));
        }
        Ok(())
    }

    pub fn history(&self) -> &[usize; 4] {
        &self.full
    }
}

/// One slot per caller binding, including ordinary ports. Projection
/// borrows the proof before grouping bindings into private region order.
pub(super) struct KvTails(SmallVec<Option<KvTail>, 2>);

impl KvTails {
    pub(super) fn get(&self, binding: usize) -> Option<&KvTail> {
        self.0.get(binding)?.as_ref()
    }
}

/// An admitted invocation holds the original feeds and exclusive output
/// loans until they move together into direct execution or region projection.
pub struct KvTailRun<'a> {
    inputs: &'a [(&'a str, crate::HostTensorRef<'a>)],
    bindings: &'a mut [DeviceIoBinding],
    tails: KvTails,
}

impl KvTailRun<'_> {
    /// Keep proofs and their original loans together through dispatch.
    pub fn submit<T>(self, invoke: impl FnOnce(BoundRun<'_>) -> T) -> T {
        invoke(BoundRun {
            inputs: BoundInputs::Compact(self.inputs, &self.tails),
            bindings: self.bindings,
        })
    }
}

/// A single use of persistent ports. Ordinary calls carry only a reference
/// slot for compact-output proofs, never their inline storage.
pub struct BoundRun<'a> {
    inputs: BoundInputs<'a>,
    bindings: &'a mut [DeviceIoBinding],
}

enum BoundInputs<'a> {
    Ordinary(RegionInputs<'a>),
    Compact(&'a [(&'a str, crate::HostTensorRef<'a>)], &'a KvTails),
}

impl<'a> BoundRun<'a> {
    pub fn new(inputs: RegionInputs<'a>, bindings: &'a mut [DeviceIoBinding]) -> Self {
        Self {
            inputs: BoundInputs::Ordinary(inputs),
            bindings,
        }
    }

    pub fn execute(self, executor: &mut Executor) -> Result<crate::DeviceBindingOutputs> {
        match self.inputs {
            BoundInputs::Compact(inputs, tails) => {
                // Check the actual writer before entering the region, as for
                // a projected destination with private port names.
                for (index, port) in self.bindings.iter().enumerate() {
                    if let Some(tail) = tails.get(index) {
                        tail.validate(executor, port.output_name().unwrap_or_default(), port)?;
                    }
                }
                executor.run_bound_host_inputs(inputs, self.bindings, Some(tails))
            }
            BoundInputs::Ordinary(RegionInputs::Tensors(feeds)) => {
                executor.run_with_device_bindings(feeds, self.bindings)
            }
            BoundInputs::Ordinary(inputs) => {
                executor.run_with_scoped_device_bindings(inputs, self.bindings)
            }
        }
    }

    /// Pair each destination with its own proof before reordering ports.
    pub fn project(
        self,
    ) -> (
        RegionInputs<'a>,
        impl ExactSizeIterator<Item = (&'a mut DeviceIoBinding, Option<&'a KvTail>)>,
    ) {
        let (inputs, tails) = match self.inputs {
            BoundInputs::Ordinary(inputs) => (inputs, None),
            BoundInputs::Compact(inputs, tails) => (RegionInputs::ScopedHost(inputs), Some(tails)),
        };
        let ports = self
            .bindings
            .iter_mut()
            .enumerate()
            .map(move |(index, binding)| (binding, tails.and_then(|t| t.get(index))));
        (inputs, ports)
    }
}

/// Check source geometry against the actual compiled writer. The writer
/// resolves the three source names and proves exclusive use of the history.
pub fn bind_kv_tails<'a, 'call>(
    graph: &Graph,
    writer: impl Fn(&str, &str, &str) -> Option<HostWriter<'a>>,
    inputs: &'call [(&'call str, crate::HostTensorRef<'call>)],
    bindings: &'call mut [DeviceIoBinding],
    pairs: &[(&str, &str)],
    positions: &str,
    require_retained: bool,
) -> Result<KvTailRun<'call>> {
    let invalid = |reason: String| RuntimeError::UnsupportedModel {
        reason: format!("caller-sized compact KV: {reason}"),
    };
    let input = |name| {
        inputs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, view)| *view)
    };
    let positions_input = input(positions)
        .ok_or_else(|| invalid(format!("supply the position Host input '{positions}'")))?;
    let &[1, rows] = positions_input.shape() else {
        return Err(invalid(format!(
            "positions '{positions}' must be batch-one [1,draft]"
        )));
    };
    if rows == 0 || !matches!(positions_input.dtype(), DataType::Int32 | DataType::Int64) {
        return Err(invalid(format!(
            "positions '{positions}' must describe a nonempty integer draft"
        )));
    }
    let captures = graph.captured_inputs_by_node();
    if pairs.is_empty() {
        return Err(invalid(
            "supply the names of the certified past/present pairs".into(),
        ));
    }
    let mut tails = KvTails(SmallVec::new());
    tails.0.resize_with(bindings.len(), || None);
    for &(past, present) in pairs {
        let history = input(past)
            .ok_or_else(|| invalid(format!("supply the retained Host input '{past}'")))?;
        let &[1, heads, capacity, width] = history.shape() else {
            return Err(invalid(format!("history '{past}' must be batch-one BNSH")));
        };
        if !matches!(
            history.dtype(),
            DataType::Float16 | DataType::Float8E4M3FN | DataType::BFloat16 | DataType::Float32
        ) || heads == 0
            || width == 0
            || rows >= capacity
        {
            return Err(invalid(format!(
                "history '{past}' must use supported KV storage with nonempty heads and width and capacity larger than draft width {rows}"
            )));
        }
        let retained_history = if require_retained {
            graph.inputs().iter().copied().find(|&id| {
                graph.value(id).name.as_deref() == Some(past) && !graph.is_initializer(id)
            })
        } else {
            None
        };
        if require_retained
            && (!history.has_live_retained_backing()
                || !(history.try_as_bytes()?.as_ptr() as usize)
                    .is_multiple_of(host_dtype_alignment(history.dtype()))
                || retained_history.is_none_or(|id| {
                    graph.outputs().contains(&id) || captures.values().any(|ids| ids.contains(&id))
                }))
        {
            return Err(invalid(format!(
                "history '{past}' needs a live original aligned Host backing and cannot also be a graph output; use ordinary full output"
            )));
        }
        let expected = [1, heads, rows, width];
        let mut matching = bindings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.output_name() == Some(present));
        let destination = matching.next().filter(|(_, b)| {
            !b.binds_input()
                && b.dtype == history.dtype()
                && b.physical_shape() == expected
                && b.logical_shape() == expected
        });
        let (Some((index, _)), None) = (destination, matching.next()) else {
            return Err(invalid(format!(
                "bind '{present}' once as an output-only buffer matching the history dtype with exact draft shape {expected:?}"
            )));
        };
        let value = graph
            .outputs()
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some(present))
            .ok_or_else(|| invalid(format!("'{present}' must be a graph output")))?;
        let info = graph.value(value);
        if info.tensor_dtype() != Some(history.dtype())
            || retained_history
                .is_some_and(|id| graph.value(id).tensor_dtype() != Some(history.dtype()))
        {
            return Err(invalid(format!(
                "compact KV pair {past} -> {present} must preserve the compiled storage dtype"
            )));
        }
        let terminal =
            info.consumers().is_empty() && !captures.values().any(|ids| ids.contains(&value));
        let writer = info
            .producer()
            .filter(|_| terminal)
            .and_then(|_| writer(past, present, positions));
        let limit = writer.as_ref().and_then(|writer| {
            let node = writer.node;
            if require_retained {
                return nxrt_ep_api::abi::plugin_host_retained_kv_tail_rows(
                    node, past, present, positions,
                );
            }
            #[cfg(feature = "staged-kv-tail-test-probe")]
            {
                nxrt_ep_api::abi::plugin_staged_caller_sized_kv_tail_rows_for_test(
                    node, past, present, positions,
                )
            }
            #[cfg(not(feature = "staged-kv-tail-test-probe"))]
            None
        });
        let Some(writer) = writer.filter(|_| limit.is_some_and(|limit| rows <= limit as usize))
        else {
            return Err(invalid(format!(
                "terminal output '{present}' from '{past}' has no caller-sized compact declaration covering {rows} rows; use ordinary full output"
            )));
        };
        if tails.0[index]
            .replace(KvTail {
                owner: writer.executor.instance_id(),
                output: writer.output,
                dtype: history.dtype(),
                full: [1, heads, capacity, width],
                rows,
            })
            .is_some()
        {
            return Err(invalid(format!(
                "'{present}' was requested twice; list each output once"
            )));
        }
    }
    Ok(KvTailRun {
        inputs,
        bindings,
        tails,
    })
}

/// Compact tails belong to a direct Host call. Routed tails are already
/// attached to each projected binding, never to the feed list.
pub(super) enum ScopedFeeds<'a> {
    Host(Option<&'a KvTails>),
    Region(
        &'a [(&'a str, RegionFeed<'a>)],
        &'a [(&'a str, &'a nxrt_tensor::map_sequence::MapValue)],
    ),
}

/// Owns the executor's one port table until the last use of its borrowed
/// addresses. Install it before populating even the first port.
pub(super) struct BindingScope<'exec, 'input, Source = ()> {
    pub(super) executor: &'exec mut Executor,
    pub(super) bindings: ExternalBindings<'input>,
    _source: Source,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PortGeometry {
    Current,
    Capacity,
}

/// Compact writes can only be authorized for the current eager call.
/// Capacity planning and graph capture require ordinary persistent ports.
pub(super) enum PortMode<'a> {
    Persistent(PortGeometry),
    Scoped(Option<&'a KvTails>),
}

/// The original owners stay mutable through feed admission. Once any
/// validation recipients are installed, execution only borrows them.
#[derive(Default)]
pub(super) struct BindingOwners<'input, 'port> {
    pub(super) direct: &'input mut [DeviceIoBinding],
    pub(super) projected: &'input mut [RegionBinding<'port>],
}

impl<'input> BindingOwners<'input, '_> {
    pub(super) fn attach(self, external: &mut ExternalBindings<'input>) {
        external.device_bindings = self.direct;
        external.regional = self.projected;
    }
}

impl<'exec, 'input> BindingScope<'exec, 'input> {
    fn stage<'port>(
        executor: &'exec mut Executor,
        bindings: &'input mut [DeviceIoBinding],
        regional: &'input mut [RegionBinding<'port>],
        mode: PortMode<'_>,
    ) -> Result<(Self, BindingOwners<'input, 'port>)> {
        let (geometry, lifetime, direct_tails) = match mode {
            PortMode::Persistent(geometry) => (geometry, RunBindingLifetime::Persistent, None),
            PortMode::Scoped(tails) => (PortGeometry::Current, RunBindingLifetime::Scoped, tails),
        };
        let mut scope = Self::from_scratch(executor, (), lifetime);
        scope.executor.bind_device_ports(
            &mut scope.bindings,
            bindings,
            regional,
            geometry,
            direct_tails,
        )?;
        Ok((
            scope,
            BindingOwners {
                direct: bindings,
                projected: regional,
            },
        ))
    }

    pub(super) fn device(
        executor: &'exec mut Executor,
        bindings: &'input mut [DeviceIoBinding],
        regional: &'input mut [RegionBinding<'_>],
        mode: PortMode<'_>,
    ) -> Result<Self> {
        let (mut scope, owners) = Self::stage(executor, bindings, regional, mode)?;
        owners.attach(&mut scope.bindings);
        Ok(scope)
    }

    /// Reservation and capture bind only persistent ports.
    pub(super) fn persistent(
        executor: &'exec mut Executor,
        bindings: &'input mut [DeviceIoBinding],
        geometry: PortGeometry,
    ) -> Result<Self> {
        let mut scope = Self::device(executor, bindings, &mut [], PortMode::Persistent(geometry))?;
        scope.bindings.finish_ports();
        Ok(scope)
    }

    /// A rejected feed cannot issue or overwrite a caller's receipt.
    fn eager<'port>(
        executor: &'exec mut Executor,
        bindings: &'input mut [DeviceIoBinding],
        regional: &'input mut [RegionBinding<'port>],
        mode: PortMode<'_>,
    ) -> Result<(Self, BindingOwners<'input, 'port>)> {
        for binding in bindings.iter().chain(regional.iter().map(|p| &*p.binding)) {
            executor.validate_binding_domain(binding)?;
        }
        Self::stage(executor, bindings, regional, mode)
    }

    pub(super) fn replay(
        executor: &'exec mut Executor,
        bindings: &'input mut [DeviceIoBinding],
    ) -> Result<(Self, BindingOwners<'input, 'input>)> {
        // The installed signature already checked exact owner identity.
        let (mut scope, owners) = Self::stage(
            executor,
            bindings,
            &mut [],
            PortMode::Persistent(PortGeometry::Current),
        )?;
        scope.bindings.finish_ports();
        Ok((scope, owners))
    }
}

impl<'exec, 'input, Source> BindingScope<'exec, 'input, Source> {
    fn new(executor: &'exec mut Executor, source: Source) -> Self {
        let mut scope = Self::from_scratch(executor, source, RunBindingLifetime::Scoped);
        scope.bindings.outputs.clear();
        scope
    }

    fn from_scratch(
        executor: &'exec mut Executor,
        source: Source,
        lifetime: RunBindingLifetime,
    ) -> Self {
        let storage = std::mem::take(&mut executor.port_storage);
        Self {
            executor,
            bindings: ExternalBindings {
                lifetime,
                inputs: storage.inputs,
                outputs: storage.outputs,
                ..Default::default()
            },
            _source: source,
        }
    }

    fn execute_bound_region<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        owners: BindingOwners<'input, '_>,
        outputs: RegionOutputs<'_>,
    ) -> Result<()> {
        self.executor
            .execute_eager_region(inputs, &mut self.bindings, owners, outputs)
    }

    fn bind_host_inputs(
        &mut self,
        inputs: &'input [(&'input str, crate::HostTensorRef<'input>)],
    ) -> Result<SmallVec<(&'input str, crate::HostTensorRef<'input>), 8>> {
        self.bindings.host_inputs = inputs;
        // Staged views have no loan slot. Only that fallback needs a set.
        let mut staged = FastSet::default();
        let mut copied = SmallVec::new();
        for (source_index, &(name, input)) in inputs.iter().enumerate() {
            let id = *self
                .executor
                .input_ports
                .index
                .get(name)
                .ok_or_else(|| RuntimeError::InputNotFound { name: name.into() })?;
            if self
                .bindings
                .inputs
                .get(&id)
                .is_some_and(|value| value.backing_source.is_some())
                || staged.contains(&id)
            {
                return Err(RuntimeError::Internal(format!(
                    "scoped graph input '{name}' is bound more than once across Host inputs/device bindings; supply exactly one input owner per graph port"
                )));
            }
            let bytes = input
                .try_as_bytes()
                .map_err(|error| EpError::InvalidTensorView {
                    reason: format!("scoped Host input '{name}' cannot be borrowed: {error}"),
                })?;
            let alignment = host_dtype_alignment(input.dtype());
            // Match the ordinary run's read-only classification: an input that
            // is also a graph output needs owned staging, because output owners
            // can move out of the executor after this loan ends.
            if (bytes.as_ptr() as usize).is_multiple_of(alignment)
                && !self.executor.graph.outputs().contains(&id)
            {
                self.bind(
                    name,
                    input.dtype(),
                    input.shape(),
                    bytes.as_ptr() as usize,
                    bytes.len(),
                    alignment,
                )?;
                self.bindings
                    .inputs
                    .get_mut(&id)
                    .expect("bound Host input metadata exists")
                    .backing_source = Some(RunBackingSource::HostInput(source_index));
            } else {
                staged.insert(id);
                copied.push((name, input));
            }
        }
        self.bindings.finish_ports();
        Ok(copied)
    }

    fn bind(
        &mut self,
        name: &str,
        dtype: DataType,
        shape: &[usize],
        pointer: usize,
        len: usize,
        alignment: usize,
    ) -> Result<ValueId> {
        let id = *self
            .executor
            .input_ports
            .index
            .get(name)
            .ok_or_else(|| RuntimeError::InputNotFound { name: name.into() })?;
        let value = self
            .bindings
            .inputs
            .entry(id)
            .or_insert_with(|| ExternalValue {
                backing_source: None,
                dtype,
                shape: Vec::new(),
                accepts_subshape: false,
                strides: None,
                fixed_stride_shape: None,
                ptr: 0,
                len: 0,
                alignment,
                device: self.executor.ep.device_id(),
            });
        value.backing_source = None;
        value.dtype = dtype;
        value.shape.clear();
        value.shape.extend_from_slice(shape);
        value.ptr = pointer;
        value.len = len;
        value.alignment = alignment;
        value.device = self.executor.ep.device_id();
        value.accepts_subshape = false;
        value.strides = None;
        value.fixed_stride_shape = None;
        Ok(id)
    }

    fn bind_host_outputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        outputs: &[TensorMut<'_>],
    ) -> Result<()> {
        let graph_outputs = self.executor.graph.outputs();
        if graph_outputs.len() != outputs.len() {
            return Err(RuntimeError::Internal(format!(
                "scoped Host graph has {} output ports but received {} buffers; bind all outputs in graph order",
                graph_outputs.len(),
                outputs.len(),
            )));
        }
        let mut ranges: SmallVec<std::ops::Range<usize>, 8> = SmallVec::new();
        for (slot, (&id, output)) in graph_outputs.iter().zip(outputs).enumerate() {
            let value = self.executor.graph.value(id);
            let invalid = |reason| EpError::InvalidTensorView {
                reason: format!(
                    "scoped Host output slot {slot} ({:?}): {reason}",
                    value.name
                ),
            };
            if output.is_absent()
                || !output.is_contiguous()
                || output.device != self.executor.ep.device_id()
                || value.tensor_dtype() != Some(output.dtype)
                || value.tensor_shape().is_none_or(|shape| {
                    shape.len() != output.shape.len()
                        || shape
                            .iter()
                            .zip(output.shape)
                            .any(|(dim, &extent)| dim.as_static() != Some(extent))
                })
            {
                return Err(invalid(format!(
                    "bind present contiguous storage on {:?} matching declared {:?} {:?}; received {:?} {:?} on {:?}",
                    self.executor.ep.device_id(), value.tensor_dtype(), value.tensor_shape(), output.dtype, output.shape, output.device,
                )).into());
            }
            output
                .validate()
                .map_err(|error| invalid(error.to_string()))?;
            let len = output
                .checked_byte_size()
                .filter(|len| *len != 0 && *len <= isize::MAX as usize)
                .ok_or_else(|| invalid("bind a nonempty output with addressable storage".into()))?;
            let alignment = host_dtype_alignment(output.dtype);
            let ptr = (output.data.0 as usize)
                .checked_add(output.byte_offset)
                .filter(|&ptr| ptr != 0 && ptr.is_multiple_of(alignment))
                .ok_or_else(|| {
                    invalid(format!(
                        "bind a live destination aligned to {alignment} bytes"
                    ))
                })?;
            let end = ptr.checked_add(len).ok_or_else(|| {
                invalid("output address range overflows; bind live destination storage".into())
            })?;
            let overlaps = |start, stop| start < end && ptr < stop;
            for (name, input) in inputs {
                let bytes = input.try_as_bytes()?;
                let start = bytes.as_ptr() as usize;
                if !bytes.is_empty() && overlaps(start, start + bytes.len()) {
                    return Err(invalid(format!(
                        "buffer overlaps input '{name}'; bind independent output storage"
                    ))
                    .into());
                }
            }
            if ranges.iter().any(|range| overlaps(range.start, range.end)) {
                return Err(invalid(
                    "buffer overlaps another output; bind independent output storage".into(),
                )
                .into());
            }
            ranges.push(ptr..end);
            let previous = self.bindings.outputs.insert(
                id,
                ExternalValue {
                    backing_source: None,
                    dtype: output.dtype,
                    shape: output.shape.to_vec(),
                    accepts_subshape: false,
                    strides: None,
                    fixed_stride_shape: None,
                    ptr,
                    len,
                    alignment,
                    device: output.device,
                },
            );
            if previous.is_some() {
                return Err(invalid("the graph repeats this output value; compile a region with distinct output ports".into()).into());
            }
        }
        self.bindings.disjoint_host_outputs = true;
        Ok(())
    }
}
impl<Source> Drop for BindingScope<'_, '_, Source> {
    fn drop(&mut self) {
        // Keep only geometry/capacity for the next call. The backing borrow is
        // still held by _source throughout cleanup, including unwind.
        for value in self
            .bindings
            .inputs
            .values_mut()
            .chain(self.bindings.outputs.values_mut())
        {
            value.backing_source = None;
            value.ptr = 0;
            value.len = 0;
        }
        self.executor.port_storage = PortStorage {
            inputs: std::mem::take(&mut self.bindings.inputs),
            outputs: std::mem::take(&mut self.bindings.outputs),
        };
    }
}

impl Executor {
    pub(super) fn scoped_capture_binding(
        &self,
        value: ValueId,
        resolved: &FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<Option<ExternalValue>> {
        if external.lifetime != RunBindingLifetime::Scoped {
            return Ok(None);
        }
        if let Some(binding) = external.inputs.get(&value) {
            let mut captured = binding.clone();
            captured.backing_source = Some(RunBackingSource::ParentValue(value));
            return Ok(Some(captured));
        }
        let Some(view) = self.views.get(&value) else {
            return Ok(None);
        };
        let Some(source) = external.inputs.get(&view.source) else {
            return Ok(None);
        };
        let Some(shape) = resolved.get(&value) else {
            return Ok(None);
        };
        if !nxrt_ir::is_contiguous(shape, &view.strides) {
            return Ok(None);
        }
        let dtype = self.value_dtypes[&value];
        let bytes = nxrt_ir::checked_expected_bytes(dtype, shape).ok_or_else(|| {
            RuntimeError::shape_overflow(format!("scoped capture value#{}", value.0), shape.clone())
        })?;
        if view
            .byte_offset
            .checked_add(bytes)
            .is_none_or(|end| end > source.len)
        {
            return Err(RuntimeError::Internal(format!(
                "scoped capture value#{} exceeds its source backing (offset {}, bytes {bytes}, source {}); correct the view geometry before lending it",
                value.0, view.byte_offset, source.len
            )));
        }
        let pointer = source.ptr.checked_add(view.byte_offset).ok_or_else(|| {
            RuntimeError::Internal(format!(
                "scoped capture value#{} address overflows; correct its source offset",
                value.0
            ))
        })?;
        let alignment = host_dtype_alignment(dtype);
        if !pointer.is_multiple_of(alignment) {
            return Ok(None);
        }
        Ok(Some(ExternalValue {
            backing_source: Some(RunBackingSource::ParentValue(view.source)),
            dtype,
            shape: shape.clone(),
            ptr: pointer,
            len: bytes,
            alignment,
            device: source.device,
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
        }))
    }

    pub(super) fn clear_scoped_run_addresses(&mut self) {
        self.decode_view_plan = None;
        self.capture.capture_warm_signature = None;
        for input in &mut self.scratch_input_infos {
            input.base_ptr = 0;
            input.root_len = 0;
            input.byte_offset = 0;
            input.backing = TensorBacking::Opaque;
            input.present = false;
        }
        // View metadata contains IDs/geometry only, but must not describe an
        // ended foreign input loan to a later eager or memoized call.
        self.views.clear();
        self.pinned.clear();
    }

    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.run_inputs(RegionInputs::ScopedHost(inputs))
    }

    pub(super) fn run_scoped_host_into(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        if !self.supports_synchronous_host_storage() {
            return Err(RuntimeError::UnsupportedModel {
                reason: format!(
                    "provider '{}' does not certify synchronous Host output loans; use kernel-owned Host outputs",
                    self.ep.name(),
                ),
            });
        }
        self.run_scoped_host_io(inputs, Some(outputs), RegionOutputs::all_bound())
    }

    pub(super) fn run_scoped_host_io(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        outputs: Option<&[TensorMut<'_>]>,
        publication: RegionOutputs<'_>,
    ) -> Result<()> {
        if !self.ep.device_id().is_host_accessible() {
            return Err(RuntimeError::UnsupportedModel {
                reason: format!(
                    "scoped Host inputs require synchronous Host access on provider '{}'. Use run_host_inputs to stage private inputs",
                    self.ep.name()
                ),
            });
        }
        let mut scope = BindingScope::new(self, (inputs, outputs));
        let copied = scope.bind_host_inputs(inputs)?;
        if let Some(outputs) = outputs {
            scope.bind_host_outputs(inputs, outputs)?;
        }
        scope.executor.execute_eager_region(
            &copied,
            &mut scope.bindings,
            BindingOwners::default(),
            publication,
        )
    }

    /// One synchronous Host-input loan plus caller-owned persistent device I/O.
    /// The latter remains a real DeviceIoBinding owner; no borrowed address is
    /// promoted into a persistent capture signature or retained after return.
    pub fn run_scoped_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.run_bound_host_inputs(inputs, bindings, None)
    }

    fn run_bound_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        tails: Option<&KvTails>,
    ) -> Result<crate::DeviceBindingOutputs> {
        RegionOutputs::bound(self.graph.outputs().len(), |outputs| {
            self.execute_scoped_region(
                ScopedFeeds::Host(tails),
                inputs,
                bindings,
                &mut [],
                &mut [],
                outputs,
            )
        })
    }

    pub(super) fn run_device_bindings<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        bindings: &mut [DeviceIoBinding],
        mode: PortMode<'_>,
    ) -> Result<crate::DeviceBindingOutputs> {
        let (mut scope, owners) = BindingScope::eager(self, bindings, &mut [], mode)?;
        scope.bindings.finish_ports();
        RegionOutputs::bound(scope.executor.graph.outputs().len(), |outputs| {
            scope.execute_bound_region(inputs, owners, outputs)
        })
    }

    pub(super) fn execute_scoped_region(
        &mut self,
        source: ScopedFeeds<'_>,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        regional: &mut [RegionBinding<'_>],
        buffers: &mut [RegionBuffer<'_>],
        outputs: RegionOutputs<'_>,
    ) -> Result<()> {
        // A Host invocation still requires Host access with zero supplied
        // inputs. A private executor can receive resident buffers alone.
        let (feeds, maps, direct_tails) = match source {
            ScopedFeeds::Host(tails) => (&[][..], &[][..], tails),
            ScopedFeeds::Region(feeds, maps) => (feeds, maps, None),
        };
        if (!maps.is_empty() || !inputs.is_empty() || matches!(source, ScopedFeeds::Host(_)))
            && !self.ep.device_id().is_host_accessible()
        {
            return Err(scoped_device_binding_error());
        }
        let maps = self.input_ports.bind_maps(&self.graph, maps)?;
        let (mut scope, owners) =
            BindingScope::eager(self, bindings, regional, PortMode::Scoped(direct_tails))?;
        scope.bindings.map_inputs = &maps;
        scope
            .executor
            .bind_region_buffers(&mut scope.bindings, buffers)?;
        let copied = scope.bind_host_inputs(inputs)?;
        if copied.is_empty() {
            return scope.execute_bound_region(feeds, owners, outputs);
        }
        if feeds.is_empty() {
            return scope.execute_bound_region(&copied, owners, outputs);
        }
        // An earlier region can also supply managed strings. Keep those
        // as tensors and stage only the Host views that could not be lent.
        let mut staged = SmallVec::<(&str, RegionFeed<'_>), 8>::from(feeds);
        staged.extend(
            copied
                .iter()
                .map(|(name, view)| (*name, RegionFeed::Host(view))),
        );
        scope.execute_bound_region(&staged, owners, outputs)
    }

    pub(super) fn run_with_capture_scope(
        &mut self,
        inputs: &[(&str, &Tensor)],
        captures: &ChildCaptureScope<'_>,
    ) -> Result<Vec<Tensor>> {
        if captures.source.lifetime != RunBindingLifetime::Scoped {
            return self.run_scoped(inputs, captures.owned, &mut ExternalBindings::default());
        }
        let mut scope = BindingScope::new(self, (inputs, captures));
        scope.bindings.parent_sources = Some(captures.source);
        let mut bound: SmallVec<ValueId, 16> = SmallVec::new();
        let mut copied: SmallVec<(&str, &Tensor), 8> = SmallVec::new();
        for &(name, tensor) in inputs {
            if tensor.dtype.bit_size() != 0
                && tensor.device().is_host_accessible()
                && tensor.layout.is_contiguous(&tensor.shape)
            {
                let bytes = tensor.as_bytes();
                let alignment = host_dtype_alignment(tensor.dtype);
                if (bytes.as_ptr() as usize).is_multiple_of(alignment) {
                    bound.push(scope.bind(
                        name,
                        tensor.dtype,
                        &tensor.shape,
                        bytes.as_ptr() as usize,
                        bytes.len(),
                        alignment,
                    )?);
                    continue;
                }
            }
            copied.push((name, tensor));
        }
        for (name, value) in captures.scoped {
            let id = scope.bind(
                name,
                value.dtype,
                &value.shape,
                value.ptr,
                value.len,
                value.alignment,
            )?;
            scope
                .bindings
                .inputs
                .get_mut(&id)
                .expect("capture metadata exists")
                .backing_source = value.backing_source;
            bound.push(id);
        }
        scope.bindings.inputs.retain(|id, _| bound.contains(id));
        scope
            .executor
            .run_scoped(&copied, captures.owned, &mut scope.bindings)
    }
}

#[cfg(test)]
#[test]
fn compact_kv_proof_follows_the_bound_port_and_its_writer() {
    use nxrt_ir::{Node, NodeId, static_shape};
    // This exercises binding only. No CPU kernel receives a compact output.
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, y, z] = ["x", "y", "z"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1, 2, 5, 3])));
    graph.add_input(x);
    for (index, out) in [y, z].into_iter().enumerate() {
        graph.insert_node(Node::new(
            NodeId(index as u32),
            "Neg",
            vec![Some(x)],
            vec![out],
        ));
        graph.add_output(out);
    }
    let build = || {
        session_build::build(
            graph.clone(),
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap()
    };
    let mut exec = build();
    let mut other = build();
    let allocate = |name: &str, rows| {
        let shape = vec![1, 2, rows, 3];
        exec.allocate_device_output_binding(name.into(), DataType::Float32, shape.clone(), shape)
            .unwrap()
    };
    let full = [allocate("y", 5)];
    let mut compact = allocate("z", 2);
    let make_proof = || KvTail {
        owner: exec.instance_id(),
        output: exec.output_index["z"],
        dtype: DataType::Float32,
        full: [1, 2, 5, 3],
        rows: 2,
    };
    let proof = make_proof();
    assert!(proof.validate(&exec, "y", &compact).is_err());
    assert!(proof.validate(&exec, "z", &full[0]).is_err());
    compact.dtype = DataType::Int32;
    assert!(proof.validate(&exec, "z", &compact).is_err());
    compact.dtype = DataType::Float32;
    // A direct call must reject the same private output ID on a foreign
    // executor before evaluating even an empty feed list.
    let direct = KvTailRun {
        inputs: &[],
        bindings: std::slice::from_mut(&mut compact),
        tails: KvTails(SmallVec::from_iter([Some(proof)])),
    };
    let error = direct.submit(|run| run.execute(&mut other)).unwrap_err();
    assert!(error.to_string().contains("certified writer"), "{error}");
    // Submitting the same output through ordinary ports never inherits
    // compact authority, even directly after a failed invocation.
    {
        let (feeds, mut ports) = BoundRun::new(
            RegionInputs::ScopedHost(&[]),
            std::slice::from_mut(&mut compact),
        )
        .project();
        assert!(matches!(feeds, RegionInputs::ScopedHost([])));
        let (port, tail) = ports.next().unwrap();
        assert!(tail.is_none());
        assert_eq!(port.output_name(), Some("z"));
    }
    // Interleaving ordinary and compact destinations cannot move a proof
    // onto a different port, when grouped into regions.
    let [ordinary] = full;
    let mut ports = [ordinary, compact];
    KvTailRun {
        inputs: &[],
        bindings: &mut ports,
        tails: KvTails(SmallVec::from_iter([None, Some(make_proof())])),
    }
    .submit(|run| {
        let (_, mut projected) = run.project();
        let (first, tail) = projected.next().unwrap();
        assert!(tail.is_none());
        assert_eq!(first.output_name(), Some("y"));
        let (second, tail) = projected.next().unwrap();
        tail.unwrap()
            .validate(&exec, second.output_name().unwrap(), second)
            .unwrap();
        assert!(projected.next().is_none());
    });
    let [ordinary, mut compact] = ports;
    let mut full = [ordinary];
    let proof = make_proof();
    let direct = KvTails(SmallVec::from_iter([Some(make_proof())]));
    {
        let scope = BindingScope::device(
            &mut exec,
            std::slice::from_mut(&mut compact),
            &mut [],
            PortMode::Scoped(Some(&direct)),
        )
        .unwrap();
        assert!(scope.bindings.has_compact_tails);
        assert!(matches!(
            scope.bindings.outputs[&z].backing_source,
            Some(RunBackingSource::CompactKvOutput { capacity: 5 })
        ));
        assert!(scope.bindings.input_backing(z).is_none());
    }
    // A later ordinary binding of the very same slot must not inherit
    // the compact write, even when its physical address is unchanged.
    {
        let scope = BindingScope::persistent(
            &mut exec,
            std::slice::from_mut(&mut compact),
            PortGeometry::Current,
        )
        .unwrap();
        assert!(!scope.bindings.has_compact_tails);
        assert!(matches!(
            scope.bindings.outputs[&z].backing_source,
            Some(RunBackingSource::DeviceBinding(0))
        ));
    }
    let mut projected = [RegionBinding::new(&mut compact, None, Some("z".into())).unwrap()];
    projected[0].project_tail(&exec, &proof).unwrap();
    for geometry in [PortGeometry::Capacity, PortGeometry::Current] {
        let error = BindingScope::device(
            &mut exec,
            &mut [],
            &mut projected,
            PortMode::Persistent(geometry),
        )
        .err()
        .expect("persistent ports must reject compact writes");
        assert!(error.to_string().contains("scoped"), "{error}");
        assert!(
            exec.port_storage
                .outputs
                .values()
                .all(|value| value.backing_source.is_none())
        );
    }
    // Identical output IDs and shapes cannot delegate a second executor.
    let error = BindingScope::device(&mut other, &mut [], &mut projected, PortMode::Scoped(None))
        .err()
        .unwrap();
    assert!(error.to_string().contains("certified writer"), "{error}");
    let mut scope =
        BindingScope::device(&mut exec, &mut full, &mut projected, PortMode::Scoped(None)).unwrap();
    scope.bindings.finish_ports();
    let external = &scope.bindings;
    assert!(external.has_compact_tails);
    assert!(matches!(
        external.outputs[&y].backing_source,
        Some(RunBackingSource::DeviceBinding(0))
    ));
    assert!(matches!(
        external.outputs[&z].backing_source,
        Some(RunBackingSource::CompactKvOutput { capacity: 5 })
    ));
    assert!(external.input_backing(z).is_none());
    drop(scope);
    let scope = BindingScope::persistent(&mut exec, &mut full, PortGeometry::Current).unwrap();
    assert!(!scope.bindings.has_compact_tails);
    assert!(!scope.bindings.outputs.contains_key(&z));
}
