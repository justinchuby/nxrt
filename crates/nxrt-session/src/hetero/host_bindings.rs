//! Routing for invocation-owned Host buffers. The session stores only port
//! identities. Addresses and owners live in one synchronous invocation.
use super::*;
use crate::{DeviceBindingOutputs, DeviceBindingTransferStats, ExternalTensorBinding};
use nxrt_executor::selected::{HostWriter, KvTail};

#[derive(Default)]
pub(super) struct BoundaryPorts {
    // Issued by the compiled writer and tied to this immutable routing table.
    persistent_aliases: HashSet<(ValueId, ValueId)>,
    inputs: HashMap<String, (ValueId, usize)>,
    outputs: HashMap<String, (ValueId, usize)>,
}

impl BoundaryPorts {
    fn index(graph: &Graph, parts: &[PartitionExecutor]) -> Self {
        let mut ports = Self::default();
        let mut shared = HashSet::new();
        let mut consumed = HashSet::new();
        for (index, part) in parts.iter().enumerate() {
            for feed in &part.input_feeds {
                let value = graph.value(feed.value);
                consumed.insert(feed.value);
                if matches!(feed.source, InputSource::External)
                    && !value.is_graph_output()
                    && !graph.is_initializer(feed.value)
                    && let Some(name) = &value.name
                    && ports
                        .inputs
                        .insert(name.clone(), (feed.value, index))
                        .is_some()
                {
                    shared.insert(feed.value);
                }
            }
            for &id in &part.output_values {
                let value = graph.value(id);
                if value.is_graph_output()
                    && let Some(name) = &value.name
                {
                    ports.outputs.insert(name.clone(), (id, index));
                }
            }
        }
        ports.inputs.retain(|_, (id, _)| !shared.contains(id));
        ports.outputs.retain(|_, (id, _)| !consumed.contains(id));
        ports
    }

    pub(super) fn route(
        &self,
        input: Option<&str>,
        output: &str,
    ) -> Result<(usize, Option<ValueId>, ValueId)> {
        let &(out, writer) = self.outputs.get(output).ok_or_else(|| {
            unsupported(format!(
                "output '{output}' must be a produced graph output with no other consuming region"
            ))
        })?;
        let past = match input {
            None => None,
            Some(name) => match self.inputs.get(name) {
                Some(&(id, reader)) if reader == writer => Some(id),
                _ => {
                    return Err(unsupported(format!(
                        "input '{name}' must be read exclusively by the region writing '{output}' and cannot also be returned"
                    )));
                }
            },
        };
        Ok((writer, past, out))
    }
}

fn unsupported(reason: String) -> SessionError {
    SessionError::UnsupportedModel {
        reason: format!(
            "mixed region binding rejected: {reason}; supply distinct ordinary tensors or use a single compatible region"
        ),
    }
}

#[derive(Default)]
pub(super) struct RegionBindings<'a> {
    pub(super) persistent: Vec<nxrt_executor::selected::RegionBinding<'a>>,
    pub(super) inputs: HashSet<ValueId>,
    pub(super) outputs: HashSet<ValueId>,
    pub(super) loans: Vec<DeviceIoBinding>,
    order: Vec<usize>,
}

#[derive(Default)]
pub(super) struct HostBindings<'a> {
    pub(super) regions: HashMap<usize, RegionBindings<'a>>,
    pub(super) bound: HashSet<ValueId>,
}

impl crate::InferenceSession {
    /// Allocate only the requested draft rows on the compiled Host writer.
    /// Allocation grants no permission to compute into this shorter output.
    /// Use `run_host_inputs_with_retained_kv_tails` to validate the complete
    /// set of loans and the current history on every invocation.
    pub fn allocate_retained_kv_tail(
        &self,
        past: &str,
        present: &str,
        positions: &str,
        dtype: DataType,
        history: [usize; 4],
        rows: usize,
    ) -> Result<DeviceIoBinding> {
        let [batch, heads, capacity, width] = history;
        if batch != 1
            || heads == 0
            || width == 0
            || rows == 0
            || rows >= capacity
            || self
                .host_alias_writer(past, present, positions)
                .and_then(|node| {
                    crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                        node, past, present, positions,
                    )
                })
                .is_none_or(|limit| rows > limit as usize)
        {
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "no retained Host writer admits {rows} draft rows for '{past}' {history:?} to '{present}' at '{positions}'. Use the ordinary full output"
                ),
            });
        }
        let child = self
            .exec
            .binding_executor(None, Some(present), dtype, &history, &history)?;
        let shape = vec![batch, heads, rows, width];
        Ok(
            child.allocate_device_output_binding(
                present.to_owned(),
                dtype,
                shape.clone(),
                shape,
            )?,
        )
    }

    /// Verify an in-place Host update against the actual compiled writer.
    /// Supply the original graph names and the exact update geometry.
    /// A routed plan requires this proof before allocating or executing a
    /// persistent input/output pair. The proof belongs to this plan only.
    /// A failed call may still modify the declared rows. Use separate buffers
    /// when replacement must be atomic.
    pub fn prepare_host_alias(
        &mut self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0
            || !self
                .host_alias_writer(input, output, slot)
                .is_some_and(|writer| {
                    crate::plugin_interop::plugin_supports_host_alias(
                        writer, input, output, slot, axis, rows,
                    )
                })
        {
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "no compiled Host writer certifies '{input}' to '{output}' at '{slot}' on axis {axis} for {rows} rows. Bind a separate output"
                ),
            });
        }
        if let Some((routing, _)) = self.exec.routed_mut() {
            let ports = routing
                .boundary_ports
                .get_mut()
                .expect("host_alias_writer resolved the ports");
            let (_, past, present) = ports.route(Some(input), output)?;
            ports
                .persistent_aliases
                .insert((past.expect("paired input"), present));
        }
        Ok(())
    }
}

impl SessionPlan {
    pub(crate) fn binding_executor(
        &self,
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        physical: &[usize],
        logical: &[usize],
    ) -> Result<&Executor> {
        if let Some(single) = self.single() {
            return Ok(single);
        }
        if physical != logical {
            return Err(unsupported(format!(
                "binding {:?} requires identical static extents, got logical {logical:?} and physical {physical:?}",
                output.or(input)
            )));
        }
        let routes = self.routing().expect("routed session");
        let (_, child) = routes.persistent_route(
            self.native_regions().as_slice(),
            input,
            output,
            dtype,
            physical,
        )?;
        Ok(child)
    }
}

struct HostRoute {
    region: usize,
    input: Option<ValueId>,
    output: Option<ValueId>,
}

impl<'a> HostBindings<'a> {
    fn register(&mut self, route: &HostRoute, graph: &Graph) -> Result<&mut RegionBindings<'a>> {
        let group = self.regions.entry(route.region).or_default();
        // Bound inputs are exclusive and never forwarded, so their IDs
        // cannot collide with the terminal outputs checked at publication.
        if let Some(id) = route.input {
            if !self.bound.insert(id) {
                return Err(unsupported(format!(
                    "duplicate binding for input '{}'",
                    graph.value(id).name.as_deref().unwrap_or("<unnamed>")
                )));
            }
            group.inputs.insert(id);
        }
        if let Some(id) = route.output {
            if !self.bound.insert(id) {
                return Err(unsupported(format!(
                    "duplicate binding for output '{}'",
                    graph.value(id).name.as_deref().unwrap_or("<unnamed>")
                )));
            }
            group.outputs.insert(id);
        }
        Ok(group)
    }
}

impl RegionRouting {
    pub(super) fn require_host_schedule(&self, native: &[Executor]) -> Result<()> {
        if self.first_device.is_some()
            || native
                .iter()
                .any(|region| !region.device_id().is_host_accessible())
        {
            return Err(crate::executor::scoped_host_graph_error().into());
        }
        Ok(())
    }

    pub(super) fn boundary_ports(&self) -> &BoundaryPorts {
        self.boundary_ports
            .get_or_init(|| BoundaryPorts::index(&self.graph, &self.partitions))
    }

    fn host_writer<'a>(&self, native: &'a [Executor], region: usize) -> Option<&'a Executor> {
        let PartitionRunner::Native(index) = self.partitions[region].runner else {
            return None;
        };
        let child = &native[index.0];
        child.device_id().is_host_accessible().then_some(child)
    }

    pub(crate) fn host_alias_writer<'a>(
        &self,
        native: &'a [Executor],
        input: &str,
        output: &str,
        slot: &str,
    ) -> Option<HostWriter<'a>> {
        let (region, Some(past), out) = self.boundary_ports().route(Some(input), output).ok()?
        else {
            return None;
        };
        let part = &self.partitions[region];
        // Only a source offer was compiled against the original port names.
        // Extracted subgraphs can have a different plugin namespace.
        let PartitionExecution::CompiledHost(_) = part.partition.execution else {
            return None;
        };
        let child = self.host_writer(native, region)?;
        let data = part.input_feeds.iter().find(|feed| feed.value == past)?;
        let index = part.input_feeds.iter().find(|feed| {
            matches!(feed.source, InputSource::External)
                && !self.graph.is_initializer(feed.value)
                && self.graph.value(feed.value).name.as_deref() == Some(slot)
        })?;
        child.host_writer(&data.name, &subgraph_value_name(out), &index.name)
    }

    fn persistent_route<'a>(
        &self,
        native: &'a [Executor],
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<(HostRoute, &'a Executor)> {
        let (route, child) = self.host_route(native, input, output, dtype, shape)?;
        if let Some(pair) = route.input.zip(route.output)
            && !self.boundary_ports().persistent_aliases.contains(&pair)
        {
            return Err(unsupported(format!(
                "persistent alias '{}' to '{}' needs prepare_host_alias approval from its compiled writer",
                input.unwrap_or_default(),
                output.unwrap_or_default()
            )));
        }
        Ok((route, child))
    }

    fn host_route<'a>(
        &self,
        native: &'a [Executor],
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<(HostRoute, &'a Executor)> {
        let ports = self.boundary_ports();
        let route = if let Some(name) = output {
            let (region, input, out) = ports.route(input, name)?;
            HostRoute {
                region,
                input,
                output: Some(out),
            }
        } else {
            let name = input
                .ok_or_else(|| unsupported("a binding needs an input or output name".into()))?;
            let &(id, region) = ports.inputs.get(name).ok_or_else(|| unsupported(format!(
                "input '{name}' must be an exclusive external input of one region and cannot also be returned"
            )))?;
            HostRoute {
                region,
                input: Some(id),
                output: None,
            }
        };
        for id in route.input.into_iter().chain(route.output) {
            let port = self.graph.value(id);
            if port.dtype().bit_size() == 0
                || port.dtype() != dtype
                || as_static_shape(port.shape()).as_deref() != Some(shape)
            {
                return Err(unsupported(format!(
                    "port '{}' expects {:?} {:?}, got {dtype:?} {shape:?}",
                    port.name.as_deref().unwrap_or("<unnamed>"),
                    port.dtype(),
                    port.shape()
                )));
            }
        }
        let child = self.host_writer(native, route.region).ok_or_else(|| {
            let port = match output {
                Some(name) => format!("output '{name}'"),
                None => format!("input '{}'", input.unwrap_or_default()),
            };
            unsupported(format!("{port} belongs to region #{} without synchronous Host access; leave that port unbound for transfer", route.region))
        })?;
        Ok((route, child))
    }

    fn dispatch_host_bindings(
        &mut self,
        native: &mut [Executor],
        inputs: RegionInputs<'_>,
        plan: &mut HostBindings<'_>,
        lane: Option<&mut DeviceLane>,
    ) -> Result<DeviceBindingOutputs> {
        if matches!(inputs, RegionInputs::ScopedHost(_)) {
            self.require_host_schedule(native)?;
        }
        let extents = self
            .inputs
            .bind_extents(inputs, |id| plan.bound.contains(&id))?;
        RegionOutputs::bound(self.outputs.len(), |outputs| {
            self.dispatch(
                native,
                inputs,
                &extents,
                lane,
                Publication {
                    bindings: (!plan.bound.is_empty()).then_some(plan),
                    outputs,
                },
            )
        })
    }

    pub(crate) fn run_persistent(
        &mut self,
        native: &mut [Executor],
        inputs: RegionInputs<'_>,
        bindings: &mut [DeviceIoBinding],
        lane: Option<&mut DeviceLane>,
    ) -> Result<DeviceBindingOutputs> {
        let mut plan = self.persistent_bindings(native, bindings, None)?;
        self.dispatch_host_bindings(native, inputs, &mut plan, lane)
    }

    pub(crate) fn run_with_kv_tails(
        &mut self,
        native: &mut [Executor],
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        tails: &HashMap<ValueId, KvTail>,
    ) -> Result<DeviceBindingOutputs> {
        let mut plan = self.persistent_bindings(native, bindings, Some(tails))?;
        self.dispatch_host_bindings(native, RegionInputs::ScopedHost(inputs), &mut plan, None)
    }

    fn persistent_bindings<'a>(
        &self,
        native: &[Executor],
        bindings: &'a mut [DeviceIoBinding],
        tails: Option<&'a HashMap<ValueId, KvTail>>,
    ) -> Result<HostBindings<'a>> {
        let mut plan = HostBindings::default();
        for binding in bindings {
            binding.require_usable()?;
            let input = binding.binds_input().then(|| binding.input_name());
            let output = binding.output_name();
            let tail = tails.and_then(|tails| {
                let &(id, _) = self.boundary_ports().outputs.get(output?)?;
                tails.get(&id)
            });
            let (route, child) = self.persistent_route(
                native,
                input,
                output,
                binding.dtype,
                tail.map_or(binding.physical_shape(), |tail| tail.history().as_slice()),
            )?;
            let name = output.or(input).unwrap_or_default();
            if !Arc::ptr_eq(binding.allocator(), child.provider())
                || binding.device() != child.device_id()
            {
                return Err(unsupported(format!(
                    "port '{name}' belongs to a different provider allocation domain; allocate the binding on this session"
                )));
            }
            if binding.logical_shape() != binding.physical_shape() {
                return Err(unsupported(format!(
                    "port '{name}' needs a full static binding, got logical {:?} and physical {:?}",
                    binding.logical_shape(),
                    binding.physical_shape()
                )));
            }
            let required = nxrt_tensor::tensor::required_binding_bytes(
                binding.dtype,
                binding.physical_shape(),
                name,
            )?;
            nxrt_tensor::tensor::validate_binding_capacity(
                name,
                binding.dtype,
                binding.physical_shape(),
                required,
                binding.allocation_bytes(),
            )?;
            if child.provider().commits_on_demand()
                && binding.committed_bytes() < binding.allocation_bytes()
            {
                return Err(unsupported(format!(
                    "port '{name}' requires fully committed storage for a static Host region"
                )));
            }
            let group = plan.register(&route, &self.graph)?;
            let mut port = nxrt_executor::selected::RegionBinding::new(
                binding,
                route.input.map(subgraph_value_name),
                route.output.map(subgraph_value_name),
            )?;
            if let Some(tail) = tail {
                port.project_tail(child, tail)?;
            }
            group.persistent.push(port);
        }
        Ok(plan)
    }

    pub(crate) fn prepare_workspaces(
        &mut self,
        native: &mut [Executor],
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
        lane: Option<&mut DeviceLane>,
    ) -> Result<crate::WorkspacePreparationReport> {
        use crate::WorkspacePreparationReport;
        let plan = self.persistent_bindings(native, bindings, None)?;
        self.inputs
            .bind_extents(RegionInputs::Tensors(inputs), |id| plan.bound.contains(&id))?;
        self.transfers.settle()?;
        let report = self.workspaces.prepare(native)?;
        let Some(first) = self.first_device else {
            return Ok(report);
        };
        // A budget or a past run cannot certify a future stream. A retained
        // lane can ask the same compiled call and stream as eager dispatch.
        let stream = if let Some(lane) = lane {
            self.ensure_device_stream(lane)?;
            lane.stream.as_ref()
        } else {
            None
        };
        let mut pending = Vec::new();
        for (index, part) in self.partitions.iter().enumerate().skip(first) {
            let PartitionRunner::Device(call) = &part.runner else {
                continue;
            };
            if !stream.is_some_and(|s| call.invocation.supports_ordered_dispatch_on(s)) {
                pending.push(format!(
                    "Device region #{index} requires scratch admission or a scratch-free certificate on its execution stream"
                ));
            }
        }
        if pending.is_empty() {
            return Ok(report);
        }
        Ok(report.merge(WorkspacePreparationReport::Deferred {
            known: crate::WorkspaceBounds::NONE,
            pending,
        }))
    }

    /// # Safety
    /// Same exclusive lifetime, alias legality and completion requirements as
    /// InferenceSession::run_with_external_tensor_bindings.
    pub(crate) unsafe fn run_external_host(
        &mut self,
        native: &mut [Executor],
        inputs: RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
        lane: Option<&mut DeviceLane>,
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        let mut plan = HostBindings::default();
        for (index, binding) in external.iter_mut().enumerate() {
            let (input, output) = binding.host_ports().ok_or_else(|| {
                unsupported(format!(
                    "'{}' requires an exclusive Host tensor for mixed execution",
                    binding.name()
                ))
            })?;
            let (route, child) = self.host_route(
                native,
                input,
                Some(output),
                binding.dtype(),
                binding.shape(),
            )?;
            let group = plan.register(&route, &self.graph)?;
            let regional = (
                route.input.map(subgraph_value_name),
                subgraph_value_name(route.output.expect("external output")),
            );
            // SAFETY: the mapped ports are exclusive to this region, and the
            // caller keeps each allocation borrowed until all loans retire.
            let loan = unsafe { binding.loan(child, Some(regional)) }?;
            loan.require_usable()?;
            group.loans.push(loan);
            group.order.push(index);
        }
        let outputs = self.dispatch_host_bindings(native, inputs, &mut plan, lane)?;
        let mut stats = vec![DeviceBindingTransferStats::default(); external.len()];
        for group in plan.regions.values() {
            for (&index, loan) in group.order.iter().zip(&group.loans) {
                stats[index] = loan.transfer_stats();
            }
        }
        Ok((outputs, stats))
    }
}
